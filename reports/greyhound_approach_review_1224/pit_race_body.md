# pit_race_body - race, line, bend, draw and body tables (greyhound/pit)

Review data for the lead, 24 Dec 2026. Read-only. Files: trouble, draw, draw2, bend, bend2, bends, line, line2, ext, dyad, sim2, racectx, life, fitness, fear, clock, cycle, weather, improve, debut, `greyhound/pit/__init__.py`, `greyhound/blocks/__init__.py`. Paths below are relative to the repo checkout. L = reports/research_ledger.jsonl line.

"Unit check" = a tiny hand-made frame run through the repo's own function (scripts/pit_race_body_unit.py): shows how the code behaves, never a result. "Diagnostic" = my re-read of the saved predictions of greyhound-residual-batch-1217 (run 50047390916, artifacts 17113973528, 17117135696, 17117593495, 17117269992, 17126508210, 17151292235, 17133748565, 17126632031; scripts/pit_race_body_{sig,stage,place}.py): data already read once, so descriptive, not a new test.

## 0. The leak question on the pit arm

**What the 17 Dec verdict rests on, and what is wrong with it.**

1. *"Outside the forward reading" does not hold.* L1655 compares +0.002545 (gain per RACE, 37 tables, on top of the BSP) with greyhound-pit-forward-1207's +0.00030 (90% -0.00085 to +0.00145). That second number is binary log-loss per RUNNER (`fastloop.py paired_vs_baseline` 996-1009), has the opposite sign (positive = worse), comes from a model with no BSP, and has only SIX of the tables (ability, trouble, connections, market, breeding, life: research/greyhound/experiments/pit_forward.json). On that test's 21,319 runners / 3,834 races = 5.56 runners a race, it is a gain of about -0.0017 a race, 90% -0.0081 to +0.0047 (scale conversion only; the two losses are not identical). +0.0025 sits inside. That forward test neither supports nor contradicts the pit arm.
2. *The failure on place is a fault of the yardstick.* The place gate scores each model by PLAIN Harville. Plain Harville over-rates favourites for second, so any sharper win model loses. Diagnostic, conditional logits by finishing stage, u = lam x log(BSP chance) + beta x residual:

| Stage | Races | lam (BSP) | beta, current residual (se) | beta, pit residual (se) |
|---|---|---|---|---|
| Winner | 134,675 | 0.98-1.00 | 0.928 (0.059) | 0.947 (0.031) |
| Second, among the rest | 134,240 | 0.62-0.63 | 0.212 (0.059) | 0.392 (0.030) |
| Third | 134,177 | 0.43-0.44 | 0.171 (0.060) | 0.295 (0.031) |
| Fourth | 134,483 | 0.29-0.30 | 0.263 (0.065) | 0.325 (0.033) |

   With the stage-2 constants fitted on 2024 only and read on Jan 2025 - Sep 2026 (83,013 races with two in the first two, 635 days), place log-loss a race:

| Comparison | Gain | 90% by day |
|---|---|---|
| pit over current, plain Harville (the registered yardstick, this subset) | -0.00140 | -0.00212 to -0.00068 |
| pit over current, discounted Harville | **+0.00242** | +0.00192 to +0.00293 |
| pit over the BSP alone, discounted | +0.00264 | +0.00205 to +0.00322 |
| current over the BSP alone, discounted | +0.00022 | -0.00012 to +0.00055 |
| BSP: discounted over plain Harville | +0.01952 | +0.01810 to +0.02093 |

   The top2 arm's +0.0206 "place gain" (L1655) is about the size of the last row: mostly the Harville discount learnt by the trees, not new information (inference).
3. *A leak of "who won" alone is unlikely; a leak of the finishing order or time is not excluded.* A winner flag would give beta near 0 for second to fourth; the pit residual's are 10-13 standard errors above 0. But a leaked time or position would also give positive betas at every stage. So the test narrows the leak, it does not clear it.
4. *Shape in time*: the pit arm's advantage is positive in every one of the 33 months Jan 2024 - Sep 2026 (diagnostic); by fold +0.003099, +0.002424, +0.001994, +0.001738 (L1655): fading, as real edges on a maturing market do, or as a table whose fit years are less representative would.

**Code audit of the join.** `blocks.attach` / `pit.attach` / `residual_batch.attach_pit`: left join on (race_id, dog_id), duplicates dropped, no asof and no date: safe only if each table is safe. In my 20 tables every per-run result passes through one of: `core.dog_lagged` / `prev_day_values` (last earlier DAY), `core.prior_window` (`allow_exact_matches=False`), `dyad.earlier`, `figs.decayed`, `kalman_days` (state read before the day's update), month-before cells (`improve.lagged_cell`, `debut._ridge_map`) or year-before fits (trouble, bend, bend2, fitness, weather). **I found no read of the race's own result in these 20 tables.** What is left:

| Residual risk | Where | Size |
|---|---|---|
| Field as run, not as carded | ln_nb_*, nx_free/in/out/press/mass, dr_pace, bd_*, rx_*, db_field_inexp, im field cell | train/serve gap on late non-runners; the BSP already knows them |
| `ck_slot` counts to the last race RUN | clock.py:48-58 | race-constant; 34 of 5,508 meetings odd (docstring) |
| A race held twice | twin_check | touched races left out of every arm (47 races, notes_pit_2024) |
| Synthetic tests only | tests/test_greyhound_pit.py:66-86, 322-340 | the "rewrite the last day" and "card equals run" tests run on synthetic frames and one last day; draw2, bend2, trials2, ability2 are not in either list there (own test files exist) |
| GBGB's back-dated dog facts | life (season kept out; sex, born static) | none seen in my tables; trainers are another reviewer's |

**The decisive test (cheap):** the live path has cached the card-time tables in S3 (`greyhound/live/card_tables/<day>`, live.py:332-335, 24 of the 37 tables). Score ONE frozen pit residual on the same races twice: (a) features from the card-time cache, written before the race, (b) features from today's nightly table. Gain(a) = gain(b) within noise clears the join for those tables; gain(b) alone positive is the leak. Column by column, the share of |a - b| > 1e-5 names the culprit. Not runnable here (no S3).

## 1. The join and registry (`pit/__init__.py`, `blocks/__init__.py`)

| Item | As coded | Weakness | Better | Verdict |
|---|---|---|---|---|
| `attach` | __init__.py:350-364, left merge, `drop_duplicates(KEY)` | no assertion on the matched share, the table's last day or `stale()`; an old table joins as NaN silently (only fastloop/residual_batch check staleness) | raise when `stale()` is True or None, or matched share on the frame's last 30 days < 0.99 x its earlier share | fix |
| `code_hash` | :133-147: hashes core.py + the file + a DEPENDS line IN THE FILE | trouble, ext, fear, fitness, clock, dyad, cycle, bends import or read xtime, ability, dyad, figs, form, life, speed but have no such line; a change in xtime.py leaves their hash unchanged, so `stored_fits`, the card cache key and `CARD_FIELD_FREE` can treat an outdated table as current | hash the transitive closure of the package DEPENDS dict and the imports | fix |
| `DEPENDS` dict | :186-188 | omits draw2-draw, bend2-bend (fine: code only) | generate from imports in a test | keep |
| `is_card_unsafe` | live.py:67-84 | weather's `wx_*` rely on the module's CARD_UNSAFE alone | keep | keep |
| Pairs of old and new tables served together | stack_model.py:38-40: draw+draw2, bend+bend2, ability+ability2, trials+trials2 | exact and near duplicates split importance and slow the fit | see the drop list | merge |

## 2. trouble (`tr_`, trouble.py) - served in the stack

Cost of a code: ridge (LAMBDA 50) of (gsr - Kalman level) on 0/1 codes, refitted each year on years before (:74-93), codes seen 200+ times, price floored at a cost, capped at 6 lengths a run.

| Name | Calculation | As-of | Sample / missing | Weakness | Better | Combine / drop | Verdict |
|---|---|---|---|---|---|---|---|
| tr_last_cost | `dog_lagged(cost, 1)` :97 | earlier days | NaN before 100k prior runs | one run, no decay by days | decayed excess (below) | trouble_mean1 (engine), xt trouble, lr_ | merge |
| tr_cost5 | mean of last 5 days :98 | earlier days | no shrinkage; n not given | a dog with 1 run reads like one with 5 | E = sum w_i (c_i - chat_i) / (sum w_i + 3), w = 0.5^(days/60) | trouble_mean3/6 | fix |
| tr_costly10 | share with cost > 1 length in last 10 :99 | earlier days | unshrunk share, hard cut | cut loses size | drop once the excess is in | tr_cost5 | drop |
| tr_clean_mean | Kalman level of gsr + cost :104-107 | earlier days | q, r fitted before 2018 | same dog level as kf_, kf2_, xt_, sf_ | give xtime's clean figure one filter | kf_gsr_mean | merge |
| tr_clean_sd | its sd | same | - | function of dates only; near duplicate of kf_gsr_sd | - | kf_gsr_sd | drop |

Table-level: (a) prices are yearly, so on 1 Jan every price steps and in December they are 12 months old; (b) composite tokens ("crd1&2") are their own code: rare combinations fall under 200 uses and cost NOTHING (`codes`, `costs.get(c, 0)`): unit check shows `crd1&2` as one code; (c) trouble is not separated from being slow away, so the price is confounded with pace. Better: cost = f(type) + g(severity) + h(bend or run-up) + track; ridge toward the additive form; expected trouble chat_i = E[cost | trap, early-pace rank, field, trip], and carry the EXCESS (trait) and the last run's cost (excuse) apart. The engine's trouble_mean3/mean1 are the residual's top features (L1031), so this is the one trouble change that could reach live money.

## 3. draw (`dr_`) and draw2 (`dr2_`) - both served in the stack

| Name | Calculation | As-of | Sample / missing | Weakness | Better | Combine / drop | Verdict |
|---|---|---|---|---|---|---|---|
| dr_win_vs_sp | Kalman level of (won - proportional SP share) by track, trip, trap; draw.py:33-46, 48-79 | state before the day | starts at 0, var 0.01; q fitted < 2018, chose 1e-6 (the then grid edge) | favourite-longshot bias read as trap bias; no pooling | dr2_win | dr2_win | drop |
| dr_win_sd | its sd | same | - | dates and counts only | - | dr2_win_sd | drop |
| dr_lead | (fastest sectional - 1/field) level | same | only races with every sectional; ties count twice | measures who is seeded there, not the trap | dr2_lead | dr2_lead | drop |
| dr_lead_sd | its sd | same | - | as above | - | dr2_lead_sd | drop |
| dr_pace_vs_field | mean esr of last 5 days less rivals' mean; :111-116 | earlier days | unshrunk; NaN for unraced | **identical formula to dr2_pace_vs_field** (draw2.py:209-211), both served | one shrunk copy (bend2's) | dr2_, bd2 input, rx_ep_* | drop |
| dr_x_pace | dr_lead x pace | same | - | product of a biased term | dr2_x_pace | dr2_x_pace | drop |
| dr2_win | precision-weighted trip state and other trips, on Shin SP; draw2.py:180-205 | state before the day | tau2 by moments; good | industry SP, not the BSP the residual starts from; almost static, so no wet/dry or resurfacing response | same filter on (won - de-biased BSP), and a second fast state (half-life 14-30 days) | trap_bias | keep |
| dr2_win_sd | posterior sd | same | - | low value | - | - | drop if pruning |
| dr2_win_other | the prior alone | same | - | already inside dr2_win | - | dr2_win | drop |
| dr2_lead | lead less the dogs' own lead chance | same | logit fitted on the early slice only, once | 2014-17 coefficients for 2026 | refit yearly as bend2 | bd2_trap_off | merge with bd2_trap_off |
| dr2_lead_sd, dr2_lead_other | sd; prior | same | - | as win | - | - | drop |
| dr2_p_lead_own | softmax of early pace and lead rate, no trap; :84-109 | earlier days | lead rate shrunk k 3 | missing pace set to the mean (0 after scaling) | trial sectional as prior | bd2_p_lead, sm2_p_lead | merge |
| dr2_pace_vs_field | as dr_ | same | unshrunk | - | shrunk | bd2 | keep one |
| dr2_x_pace | dr2_lead x pace | same | - | - | - | bd2_u holds it | drop |

Tested: draw2+bend2 passed (L935, RMSE -0.00108, z -7.3; combo L963) and were ADDED to draw+bend, not swapped in. A trap bias against the BSP exists but is small: trap 1 A/E 0.988, trap 5 1.0094 (L885).

## 4. bend (`bd_`) and bend2 (`bd2_`) - both served in the stack

| Name | Calculation | As-of | Sample / missing | Weakness | Better | Verdict |
|---|---|---|---|---|---|---|
| bd_u | logit score of leading, 10 inputs, fitted on years before; bend.py:100-134 | earlier days; fit on earlier years | inputs unshrunk, NaN -> mean | trap linear and the same at every track | bd2_u | drop |
| bd_p_lead | softmax of bd_u | same | - | - | bd2_p_lead | drop |
| bd_exp_pos | rank over **100 Gumbel draws, the same draws for every race of a year, seed = the year**; :86-97, 135 | same | - | the draws' error is a fixed trap offset that changes on 1 January: unit check, six EQUAL dogs read 3.79, 3.21, 3.35, 3.66, 3.81, 3.18 with seed 2025 and 3.52, 3.34, 3.63, 3.55, 3.29, 3.67 with 2026 (true 3.5 each) | exact form, already in bd2_exp_pos | **drop before 1 Jan 2027** |
| bd_p_win | second logit on u, fsr, gsr, trap | same | - | NaN -> mean | bd2_p_win | drop |
| bd2_u | as bd_u with trap dummies, shrunk pace, track x trap offset; bend2.py:75-111, 156-168 | same | K_PACE 2, K_RATE 3, K_TRAP 50, hand-set | yearly refit; shrinks a debutant to the FIELD mean, not to a trial or grade | prior = trial sectional + offset, else grade par | keep |
| bd2_p_lead | softmax | same | - | - | - | keep |
| bd2_exp_pos | 1 + sum sigmoid(u_j - u_i) :114-125 | same | exact (unit check 3.5) | monotone in u within a race | - | keep |
| bd2_trap_off | log((leads+50)/(expected+50)) | earlier years | shrunk | expanding, never forgets | half-life about 2 years | keep, absorb dr2_lead |
| bd2_crowd | P(a dog 1-2 traps away arrives within DELTA) :128-153 | same | DELTA 0.5 unfitted | direction ignored: being crowded matters when the neighbour is AHEAD and moving across | weight by lean (line) and P(j ahead) | fix |
| bd2_crowd1 | adjacent only | same | - | subset of crowd | - | drop |
| bd2_p_win | winner logit | same | - | no price, weaker than the stack | - | keep |

## 5. bends (`bn_`) - research only, failed (batch 44, L886: RMSE -0.0003, z -1.9)

Shared formula: `earlier(dog, dn, feed[c], "mean", n=5)` bends.py:291-303, day-mean of last 5 earlier days, no shrinkage, count in bn_n. All as-of clean.

| Names | Weakness | Verdict |
|---|---|---|
| bn_pos_first, bn_pos_last, bn_pos_last_vs, bn_pos_last_rank, bn_pos_first_rank | positions are INTERPOLATED between the sectional rank and the finish (:246-255), so bn_pos_last is mostly the finishing position again | drop |
| bn_gain_late, bn_gain_all | gain_late = interpolated last bend less finish: a fixed share of gain_all by construction | drop |
| bn_sec_rank | rank, not lengths; duplicate of early-pace features | drop |
| bn_led, bn_led_late, bn_lost_lead, bn_chl, bn_eased | raw shares of 5; led duplicates the engine | drop |
| bn_tr_early, bn_tr_mid, bn_tr_late | zone counts; the parse is the best of the four in the repo | move the PARSER to core for trouble and fear, drop the columns |
| bn_n | - | drop |

## 6. line (`ln_`, served in the stack) and line2 (`ln2_`, failed: L936 RMSE +0.0003, z +2.4)

| Name | Calculation | Sample / missing | Weakness | Better | Verdict |
|---|---|---|---|---|---|
| ln_path_hab | career mean of 1/2/3 path codes line.py:149 | unshrunk, no decay, NaN with none | a dog's line is where it was DRAWN: rails comments come from low traps | residual path = path - E[path given trap], decayed (hl 90 days), K 2 toward the trap's expected | fix |
| ln_path_drift | last 2 days less all before :151 | needs 1 + 1 | pure noise at small n (unit check: noise sd 1.0 on a 1-3 scale with 1 earlier run, 0.63 with 10) | (m2 - m0) x n2 n0/(n2 n0 + 4) or posterior slope | fix |
| ln_brk_drift, ln_ep_drift, ln_led_drift | same form :152-153 | no code counted as 0 | same noise | same shrinkage | merge to one "early role drift" |
| ln_trap_mis | trap - (2.5 path - 1.5) :158 | - | 2.5/-1.5 map hand-set | with the corrected line | keep |
| ln_trap_mis_abs | absolute value | - | trees find it | - | drop |
| ln_trap_vs_best | distance from the mean trap of 1sts and 2nds :160 | unshrunk | mean of traps 1 and 6 is 3.5, a trap it never ran from | shrunk residual by trap zone | drop |
| ln_trap_vs_usual | trap - mean trap | - | the manager's seeding: useful | median of last 5 | keep |
| ln_first_trap | never run from it | - | fine | merge with im_cover | keep |
| ln_form_near_trap | mean finish near this trap less overall :165-174 | **unshrunk**, no opposition adjustment | small samples dominate | (n_near / (n_near + 6)) x (mean of (beaten lengths less expected) near - overall) | fix |
| ln_nb_squeeze | neighbours' lean toward this box :188-193 | no line -> **0, same as "no squeeze"** | NaN as zero; ignores arrival | add "neighbours known" count, or prior lean by trap | keep |
| ln_nb_conflict | squeeze x own lean across | as above | - | - | keep |
| ln_nb_vacant | empty adjacent boxes 0-2 :195 | - | trap 1 with trap 2 empty = trap 3 with one side empty; which SIDE matters | two flags (inside, outside) with wall kept apart | merge with nx_free_* |
| ln_nb_brk | neighbours' break less own | no code = 0 | - | - | keep |
| ln2_sq1, ln2_sq2, ln2_sq, ln2_conflict, ln2_close, ln2_collide, ln2_collide_harm | line2.py:97-116: exp(-gap/1 length) x lean geometry (x harm) | missing neighbour or no timed sectional -> 0; about a third of runs have no expected sectional (ext.py docstring) | sq = sq1 + sq2 (redundant); scale 1 length unfitted; harm is contaminated (section 7) | as bend2 crowd fix | drop table |

## 7. ext (`nx_`) - failed alone (L733 +0.7 z) but in the 37-table pit arm

Residual r = lengths slower than expected; rc = r - the RACE mean, which INCLUDES the rater's own r (ext.py:98-106; the docstring admits it).

| Names | Weakness | Better | Verdict |
|---|---|---|---|
| nx_own_out, nx_own_in | unit check: a dog that only runs 5 lengths better than expected and touches no one is charged +0.77 lengths of "harm" (5/6, shrunk) | centre on the race mean WITHOUT the rater and the victim's own prior level: harm = sum (r_k - mean over j not in {N, k} of r_j) / (n + K); unit check: -0.07 | fix or drop |
| nx_in, nx_out, nx_sum | same fault, transferred to the neighbour; vacant = 0 = "average" | same | fix or drop |
| nx_n | evidence count, a career-length proxy | - | drop |
| nx_free_in, nx_free_out | 1 also when there is a WALL (trap 1, 6) | flags apart | merge with ln_nb_vacant |
| nx_victim | difference of two shrunk means, K 5 each | shrink the difference: d x n_b n_f / (n_b n_f + K (n_b + n_f)) | drop |
| nx_mass_in, nx_mass_out, nx_mass | log weight ratio x exp(-gap); needs sectionals | tested, nothing | drop |
| nx_lat_out, nx_lat_in, nx_press | subset less the mean that contains the subset | - | drop |

## 8. dyad (`dy_`) - failed twice (L725 z -1.9, L733 z +0.8)

| Names | Weakness | Verdict |
|---|---|---|
| dy_edge | S/(N+2) summed over rivals: residual persistence of the dog, not the pair (r_B - r_A contains each dog's own unmodelled level) | drop; if kept, subtract both dogs' mean residual |
| dy_ahead | share in front less half: ability, not a pair effect | drop |
| dy_best, dy_worst | extremes of noisy means, grow with the number met | drop |
| dy_pairs, dy_meets | familiarity; race-relative only weakly | drop |
| dy_curl, dy_curl_race | absolute value of noise: biased up at small N; race constant | drop |

77% of runners have a value (notes_pit_2026-06-01.json rows_matched 0.7715).

## 9. sim2 (`sm2_`) - failed: L944 RMSE +0.0006, z +3.9 (worse)

| Names | Weakness | Better | Verdict |
|---|---|---|---|
| sm2_p_lead, sm2_p_win, sm2_p_top2, sm2_exp_bend, sm2_p_crowd, sm2_lost, sm2_win_logit, sm2_win_vs_best | **the same 300 draws for every race of a field size** (sim2.py:175-178, 337-341), so simulation error is a fixed trap bias. Unit check, six equal dogs, no collisions: p_win 0.200, 0.177, 0.170, 0.123, 0.187, 0.143; sd over seeds 0.0216 on 0.167. win_vs_best and win_logit are transforms of p_win | (i) antithetic pairs AND permute the slot of each draw set over all k! or k cyclic shifts; (ii) or quadrature: P(win) = integral phi(x) prod Phi(...) after integrating the checks; then retest once | the failed test was run with a biased instrument: retest only as (i), else drop |
| sm2_early, sm2_run | shrunk level toward the track-class par (365 days), good construction | feed bd2 | merge into bd2 |
| sm2_line_box, sm2_evid, sm2_prior | inputs | - | drop |

Constants are fitted by Nelder-Mead over 11 parameters on 4,000 races of about 2014-17.

## 10. racectx (`rx_`) - failed: L938 RMSE +0.0005, z +4.1

`rx_rating`, `rx_ep` decayed means of gsr and esr (half-life 3 RUNS, unshrunk, not linked across tracks); `rx_rating_rank`, `rx_rating_vs_mean`, `rx_gap_to_top`, `rx_ep_rank`, `rx_ep_gap_to_top` race-relative; `rx_n_rated`, `rx_field_sd`, `rx_top2_gap`, `rx_n_debut`, `rx_n_lt3`, `rx_n_ep_strong`, `rx_n_ep_near_top` race constants (racectx.py:46-86). As-of clean. Weakness: another level on raw gsr where the stack has several better ones; race constants cannot act alone in a race softmax. `field_sd` over 2 rated dogs is not flagged; `ep >= thr` with NaN counts as False. **Verdict: drop the dog columns; keep the race constants as inputs of the CALIBRATION layer (temperature by field uncertainty), not of the trees**: T = exp(a0 + a1 n_lt3 + a2 field_sd + a3 field size).

## 11. life (`lf_`) - served in the stack

| Name | Calculation | Weakness | Better | Verdict |
|---|---|---|---|---|
| lf_age_days | today less the 15th of the birth month life.py:44 | duplicate of the engine's age_months | - | drop one |
| lf_bitch | sex | fine | - | keep |
| lf_wt_vs_mean, lf_wt_change | weigh-in | card-unsafe, left out | - | keep out |
| **lf_trials, lf_days_since_trial, lf_trial_vs_level** | dead: `clean` drops trials; unit check 0 / NaN / NaN | known since 17 Nov (feature review B2) and STILL built, served and in the 17 Dec pit arm | read tl_/tl2_ | **drop** |
| lf_grade_change | grade - last grade, same family | lower-is-better ladder; NaN across families; not a time-equivalent | difference of class pars in lengths at (track, class) | fix |
| lf_dist_change | metres | - | - | keep |
| lf_runs_at_grade, lf_wins_at_grade | counts keyed on race_class over ALL tracks; A3 at one track is not A3 at another | raw count grows with career; win rate never formed | key track + class; (w + 6 p0)/(n + 6) and log1p(n) | fix |
| lf_runs_at_track, lf_runs_at_trackdist | career counts | raw | log1p, plus days since last here | keep |
| lf_runs_30d | hard 30-day window | step as a run falls out | ff_out_21 | drop (dup ff_) |
| lf_drop_streak | consecutive drops :87-88 | "today unchanged" resets to 0: unit check A3-A4-A5-A5 reads 0 at the second A5 though it is two grades down | grades below its best of last 6 months | fix |

## 12. fitness (`ff_`) - z -2.4 alone (L733, fail)

`ff_out_4/10/21/45/90/180`, `ff_m_10/45/180`, `ff_hit_10/45`, `ff_trial_21/90`: sum of dose x exp(-days/tau) on earlier days, trials included (fitness.py:114-134). `ff_tsb`, `ff_mono` functions of two of them. `ff_pred`: ridge of the time residual on the 13 states, refit every 12 months. As-of clean; the best-built load measure held. Weakness: 13 collinear states; the standard trip dose ignores effort (a win by 6 lengths = a stroll); yearly refit. ff_pred trained on TIME residual, not on the price residual. Better: keep ff_out_10, ff_out_45, ff_trial_21, ff_hit_10, ff_pred; refit monthly; add a cubic of days off as input; second target = won less BSP chance. **Verdict: keep 5, drop ff_out_4, ff_out_21, ff_out_90, ff_out_180, ff_m_10, ff_m_45, ff_m_180, ff_hit_45, ff_trial_90, ff_tsb, ff_mono.**

## 13. fear (`fr_`) - z -1.1 (L733, fail)

`fr_early`, `fr_mid`, `fr_late` (severity x 0.7 per clean pass), `fr_raw_early` (half-life 180 days), `fr_clean_early`, `fr_last_sev`, `fr_last_days`, `fr_n`, `fr_renew`, `fr_recover`, `fr_resil` (fear.py:127-222). As-of clean. Weakness: bends 2-4 are "mid" at every trip (bend 4 is the LAST bend of a four-bend race, the first two bends are the whole of a sprint); all constants (0.7, 180, 60, 3, severities 1-4) hand-set; fr_n is career length; clean day at no risk (led throughout) counts like a pass in traffic; fr_resil differences two noisy sectionals with no control subtracted, though the control is computed (:196-202) and only noted (regression to the mean). **Verdict: drop as a table; keep fr_early only as the "excuse/trait" input of the merged trouble block.**

## 14. clock (`ck_`) - z +0.4 (L733, fail)

`ck_wait`, `ck_slot`, `ck_session`, `ck_dst`, `ck_dark`, `ck_fireworks`, `ck_days_since_fw` are the same for all runners: nothing alone in a race softmax. `ck_slot` reads the largest race number RUN (abandonment). `ck_days_since_fw` is a day-of-year clock. `ck_habit_gap`, `ck_habit_abs`, `ck_habit_n`, `ck_session_new`, `ck_dark_share`, `ck_dark_new` dog-level, clean (clock.py:225-279); `ck_dark_new` NaN for debutants after dark, 0 by day. `ck_wait_slope`, `ck_wait_pred`: per-dog slope shrunk by 18,000 min^2, no residual-variance term. **Verdict: drop; keep ck_habit_abs and ck_session_new only if a price model still wants them.** Race-level clock belongs in a time-of-day calibration.

## 15. cycle (`oc_`) - fails (L725 z -1.0, L733 +1.2)

`oc_b_days`, `oc_b_back_days`, `oc_b_runs_back`, `oc_b_gap`, `oc_b_n`, `oc_b_cycle`, `oc_b_phase`, `oc_b_due`, `oc_b_none_age` and the dog control `oc_d_days`, `oc_d_back_days`, `oc_d_runs_back`, `oc_d_gap`, `oc_d_n` (cycle.py:41-88). Bug: the docstring says "trials count as running" but the build reads only `df`, from which trials are dropped, and never `ctx["trial_runs"]`: a bitch trialled inside her gap is still "in season". A 49-day injury = a season. A missed season doubles the cycle. **Verdict: drop; rows_matched 0.28.** For returners: days off, trials since, and the first run back (im_back_exp) do the job.

## 16. weather (`wx_`) - no reading after Aug 2025 (feature review D7; docstring)

`wx_temp`, `wx_rh`, `wx_wspd`, `wx_u`, `wx_v`, `wx_slp`, `wx_rain`, `wx_pred_variant` (weather.py:71-100). All race constants, observed at the off (nearest +-90 min, may be after it), card-unsafe. Missing wind set to 0 in the learnt part (:85). Going variants failed before (L890). **Verdict: drop from the nightly build**; the only live use is inside past-run figures.

## 17. improve (`im_`) - 0.0000 on the stack (L776, fail)

| Names | Calculation | Weakness | Better | Verdict |
|---|---|---|---|---|
| im_nth_track, im_nth_trip, im_class_exp, im_break_exp, im_back_exp, im_age_exp | mean innovation in the cell, months before, k 50, less the pool improve.py:445-462 | MARGINAL means of overlapping cells; expanding for ever | one additive ridge of the innovation on all cell dummies, monthly, half-life 24 months | merge |
| im_exp_sum, im_mkt_sum | the sum of eight marginals | **double counts**: a debutant is "first at the track", "first at the trip", "first in the trap" at once, each cell carrying the same effect | the ridge's fitted value | fix |
| im_ev_var | mean log variance ratio | a real uncertainty input; race-relative by nature | feed the per-dog temperature | keep for calibration |
| im_cover | share of 5 conditions met | fine | - | keep |
| im_runs | log(1 + outings) complete careers only | dup runs_before | - | drop |
| im_slope_run | ridge slope over 6 runs, +8 | per RUN not per day; fm_/fq_ slopes exist | days | merge with fm_ |
| im_curve | second difference of 6 raw figures | noise sd = sqrt(3) x the pair mean's sd | - | drop |
| im_sec_up, im_home_up, im_beat_up | last 2 less 4 before, unshrunk | noise as ln_ drifts | shrink by n | merge |
| im_home_hid | standardised difference | - | - | drop |
| im_hidden | learnt excuse score of the last 3 runs :234-305 | monthly refit, fitted: the best idea of the table; target is the next TIME innovation | second target: next run won less BSP chance | **keep, move to the trouble block** |
| im_uncashed | sum since last run above level | unbounded, grows with the gap | - | drop |

## 18. debut (`db_`) - z -2.7 (L776, fail by 0.3 SE); sp-debut rules failed (L1028)

w = 1/(1+n) (n + 20 when the start is unseen); every rate over strictly earlier days (`_prior`), sire and dam with the dog's own runs taken out: good.

| Names | Weakness | Better | Verdict |
|---|---|---|---|
| db_w, db_field_inexp | fine | - | keep |
| db_sire_first_lsp_w, db_sire_early_ae_w, db_sire_early_fld_w, db_dam_early_lsp_w, db_dam_early_ae_w, db_dam_early_fld_w | proportional SP; run-weighted, not dog-weighted (one litter-mate's 3 runs = 3 votes); duplicates pg_, br_ | average within progeny first; de-biased BSP | merge with pedigree |
| db_age_debut, db_bitch_w | ok; bitch_w = bitch x w | - | keep / drop |
| db_trk_deb_lsp_w, db_trap_deb_lsp_w, db_grade_seed_w | near null (docstring) | - | inputs only |
| db_ft_track, db_ft_trip, db_ft_fam | 0 for "not first" | overlap im_nth_* | merge |
| db_prior_lsp, db_prior_gap | ridge map, monthly, first ten runs; the useful output | target the log BSP share | keep |
| **db_tt_gap**, db_trial_gap_w | **own BEST time (min over n, trials and races) against the rivals' MEAN** debut.py:330-342 | grows with the number of runs, not ability: unit check for equal dogs with 2 lengths of run noise, 0.0 lengths at 1 run, 1.69 at 3, 3.08 at 10, 4.08 at 30; also trials against races with no offset (tl2_ fits one) | gap = shrunk mean of rivals less own shrunk mean, times race-scaled trials: m_i = (sum t + K par)/(n + K), K about 2; or replace by xt_tot_vs_field | fix or drop |

## 19. What is missing (race and body)

1. **Tonight's track**: a within-meeting state for trap, early pace and going from the meeting's EARLIER races (discovery info-06). No ledger result found on greyhounds. Usable only in the SP lay (placed about 10 minutes before the off, L1639), not at card time. b_trap(r) = kalman over races before r of (lead or win - expected), prior dr2 state, obs noise from draw2's r. Needs results within about 10 minutes and a check that the SP does not already hold it.
2. **One contact model** instead of six (bd2_crowd, nx_*, ln_*, ln2_*, sm2_p_crowd, first_bend block): P(contact i,j) = logit(closeness of arrival, lane convergence, trap gap, trip), label = an interference code at bends 1-2 on either dog (core.INTERFERENCE), fitted monthly. Output: expected cost = sum P x tr price. The labels are on 12 years of runs; every present version uses hand-set geometry.
3. **Expected trouble** (tr excess), section 2.
4. **Discounted Harville** as a shared function for place and any stage beyond first (section 0).

## 20. Counts

Columns in the 20 modules (COLUMNS): trouble 5, draw 6, draw2 9, bend 4, bend2 7, bends 17, line 15, line2 7, ext 15, dyad 8, sim2 13, racectx 14, life 15, fitness 16, fear 11, clock 15, cycle 14, weather 8, improve 19, debut 20 = 238. All 238 are named above.

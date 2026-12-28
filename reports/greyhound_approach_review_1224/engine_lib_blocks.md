# engine_lib_blocks - lib, etime, ability, blocks/*, memory, fastloop (24 Dec 2026)

Commit read: b5806bd4. Nothing in the repository was changed. "UC" = unit check on a hand-made frame (scripts/unit.py, scripts/unit2.py beside this file): it shows how a formula behaves, it is never a result. "Inference" marks what was not measured.

## A. What is built, and what is card-safe
- `fastloop.build_cache` (fastloop.py:110-139): `runs_through` (GBGB 2018 on, track.py:390) -> engine blocks base, parity, hrb, lib, times, intent, ability, etime -> modelling rows (no trials, field >= 4) from 2020-06-01. Card-safe = all blocks less `CARD_UNSAFE` and `CARD_UNSAFE_PREFIXES` (live.py:67-80, fastloop.py:181). UC: 408 card-safe columns; the residual bars two (`gp_bsp_ae_car`, `gp_bsp_mkt_car`), leaving 406.
- `sp_offset_forward.card_frame` (:147-172) serves with the same engine, same blocks and `fl.PRICE_YEARS`. `blocks/*`, `memory.py` and `pit/*` are not in the live residual.
- As-of rule: every dog window goes through `DogDays.prev` (one row a dog a day, lag one day) or `model.lagsafe` (strictly earlier days). I found no same-day or same-race leak in lib, etime, ability or the blocks. The 20 Nov cut check (ledger greyhound-cut-check-1120, run 44741593052) agrees: 406 of 408 agree on at least 99% of runners.
- Only 69 of the 408 card-safe columns are race-relative by name (`_z`, `_gap`, `_rank`, `_vs_field`, `_zu`; UC). 22 were constant in every race of the synthetic frame, so they act in a race softmax through interactions only.
- `live.base_features` (:259-262) passes no `card_unsafe_prefixes`; `stack_model.features` drops them again (stack_model.py:77), so there is no live effect. Pass them anyway.

### A1. DATED BUG: the price years end at 2026
`fastloop.py:62 PRICE_YEARS = "2018-2026"`; `model.load_prices` (:377-392) keeps files with year <= 2026; read by `build_cache` (:121) and `card_frame` (sp_offset_forward.py:169). From the first 2027 race:
1. Serving: a 2027 run has no BSP. UC with the BSP stopping 40 days before the last day: 14 of the 16 `gp_bsp_*` card-safe columns go 100% NaN (all but the two career means, which the residual already bars). Long windows empty progressively as dogs run.
2. Refit: 2027 rows have `bsp_p_norm` NaN, and `fit_rows` (sp_offset_challenger.py) keeps only wholly priced races. The February refit gets no January race, `previous_scores` returns "no rows in the month just ended", and the lay cut falls back to the early-stop cut. The refit's worth is recency (+0.000410 a race, ledger greyhound-refit-cadence-1207).
3. Nothing raises: LightGBM takes the NaN, `serve_health` checks GBGB only.
Fix: `f"2018-{day.year}"` at both callers plus a health check. fastloop.py is not in CODE_FILES, so the cache hash does not move. `research/greyhound/score_full.py:56` has the same literal. live.py uses `today.year` and is right.

## B. lib.py (26 columns, all in the live residual)

| name | calculation (file:line) | as-of | size, shrinkage, missing | weakness | better estimator | combine | verdict |
|---|---|---|---|---|---|---|---|
| lb_elo | R += 24(S-E), S share beaten, E mean pairwise 400-scale logistic (lib.py:56-94) | earlier days | start 1500, NaN on debut | zero-sum in each race, so a pool that never meets another keeps mean 1500 whatever its class; one start for A1 and A11; constant K; no time off; trap and trouble ignored | R0 = decayed mean R of the class at the track; K_n = 24(1+4/(1+n)); E from R + trap term; R shrinks to the class mean by exp(-gap/365) | league rating (pit) is the fitted form | fix |
| lb_elo_n | finishes before | same | count | same as runs_before but for DNFs (UC monotone equal) | - | runs_before | drop |
| lb_elo_z, _gap | (R-mean)/sd, R-max among rated runners | same | sd on 2+ | unrated rivals ignored; sd of 2 dogs unstable | (R-mean)/sqrt(sd^2 + s0^2), unrated filled with the class mean | - | fix |
| lb_elo_field | race mean | same | - | race constant | - | interaction only | drop unless interacting |
| lb_kr | local-level filter on GSR, r=6, q=0.5 per 30 d (x2 under 5 runs), init 9 (lib.py:97-136) | earlier days | prior = class mean of runners (:260-271); NaN on debut though the prior is known | hand constants; one noise for all trips, a troubled run weighs as a clear one; time off widens the spread but never moves the mean; GSR not linked between tracks | m = m_class + rho^gap (m - m_class); r_i = r_trip(1 + a trouble); constants by walk-forward likelihood; debut = prior | ability2 (built, pit only) | fix |
| lb_kr_sd | posterior sd | same | - | does not depend on trouble or trip | as above | ab_kr_var is its square | keep |
| lb_kr_n | GSR readings before | same | count | identical to ab_dog_n | - | ab_dog_n | merge |
| lb_kr_z, lb_kr_gap | race z, gap to best | same | rated only | debutants dropped from the field mean | use the prior for them | ab_kr_zu | keep |
| lb_kr_vs_par | kr - grade_par (winners' unshrunk all-time mean GSR, metrics.py:309) | same | none on the par | a mean of runners against a mean of WINNERS, the par unshrunk and never decayed | kr - decayed, shrunk runner mean of the class | - | fix |
| lb_fl1_n, _wins, _wr; lb_fl3_n, _wr | next 3 runs of the last race's (last three races') field, their wins, (w+.5)/(n+3) (lib.py:139-207) | earlier days | shrunk by 3 runs | a win two grades lower counts as any win; ignores the price; the count is mostly days since the race; for lags 2 and 3 the dog's own later runs are inside its own form line | sum over rivals j != self of (share beaten - E_BSP[share beaten]) / (n + 6) | - | fix; drop _wins (= n x wr) |
| lb_fb_cross, lb_fb_cross_w | pairs whose running lines run against their traps; weight exp(-gap in esr / 2) (lib.py:210-238) | same | NaN without a path | a step: lines 1.02, 1.01, 1.00 are two crossings a dog (UC); traps 1 and 6 count as 1 and 2; noise in path_mean6 ignored. `lb_fb_cross_w` is listed among the residual's top features (ledger greyhound-sp-offset-stage2-1120, 20 Nov 21:20Z) | sum_j Phi((path_i - path_j)/sqrt(s_i^2/n_i + s_j^2/n_j)) for trap_i < trap_j (sign reversed otherwise) x exp(-abs(d esr)/2) x exp(-(abs(d trap)-1)) | fb2, bend2 | fix |
| lb_fb_esr_nearest | smallest gap in esr_mean3 to a rival | same | inf -> NaN | any trap, sign lost | nearest within 2 traps, signed | squeeze | fix |
| lb_brk_days, lb_brk_runs | days, runs since a gap of 42+ days (lib.py:241-259) | dates only | debut counts as a return | a hard 42; a first run and a return look the same | gap g_max with exp(-days since/60); debut flag | days_since, life table | fix |
| lb_brk_days_bitch | the same where sex = b | sex from last run | NaN for dogs | a masked copy | interaction bitch x days is available to the tree | lb_brk_days | drop |
| lb_cv_gsr_mean3, _max6, _ewm, _ewm_z | GSR re-made with a class-adjusted night median (lib.py:262-283) | earlier days | grade deviation and median UNshrunk | since 11 Nov the engine's own variant carries the class term, shrunk (metrics.py:207-222); UC Spearman to gsr_* 0.991-0.999. On real data, as race-centred columns: 0.508 against 0.497 for gsr_ewm (greyhound_model.md 41) | one figure, day-decayed | gsr_ewm | merge |

## C. etime.py (21 columns, all in the live residual)

| name | calculation | weakness | better | verdict |
|---|---|---|---|---|
| et_last_rel, et_mean3_rel, et_wmean6_rel, et_best6_rel | rel = (time - variant)/std - 1, last / mean 3 / weights 6..1 / min 6 (etime.py:62-99) | runs, not days; near tn_gsr_* (UC 0.996-0.998); best of 6 falls with the number of runs | one day-decayed mean; best as mean - c_n sd | merge |
| et_last_s, et_mean3_s, et_wmean6_s, et_best6_s, et_eb_s, et_sec_eb_s, et_runin_eb_s, et_split_s, et_sd_s (9) | std_today x (1 + rel) (:120-127, 134) | raw seconds: mostly the track and trip; inside a race a monotone copy of rel; seven of the nine (last, mean3, wmean6, best6, sectional, run-in, split) have no race-relative form at all | (x_i - mean_race x)/0.08 lengths, negative faster | fix: replace all 9 |
| et_eb_rel | (n x career mean + 3 x class mean)/(n+3), class = track x race_class, earlier days (:101-116) | the career mean never forgets (a puppy run weighs as last week's; known since greyhound_model.md 41.1, fixed only in pit/xtime); class mean unshrunk; winners' standard not linked between tracks; same percent assumed at every trip. Every et_ field column rests on it | (sum w_k r_k + K m_class)/(sum w_k + K), w = exp(-age/tau), tau, K by walk-forward likelihood; m_class shrunk to the population | fix |
| et_sd_rel | sqrt(((n6-1) sd6^2 + 3 pop)/((n6-1)+3)) (:128-133) | pop uses (rel - mean of n earlier runs)^2, inflated by 1+1/n; the first days fall back to the whole frame's mean (2018 rows only, never in the fit from Jun 2020) | multiply the residual^2 by n/(n+1) | fix |
| et_n | valid rel runs | lb_kr_n (UC 0.999) | - | drop |
| et_gap_best_len, et_gap_second_len, et_rank, et_z | race forms of et_eb_s (:136-144) | inherit the career mean; no uncertainty | on the decayed estimate | fix |
| et_p_fastest | p_best with 400 draws, sd = the dog's run sd | leaves out the uncertainty of the mean: a debutant's sd equals a proven dog's; slot bias (D1) | sd_pred^2 = s^2(1 + 1/(n_w + K)); quadrature | fix |

Also: `OUTLIER = 0.1` (:47, 61) is applied to the sectional too. At a 4.6 s sectional (illustrative, not a measured standard) that is 0.46 s, 5.75 lengths, so badly missed breaks are deleted from the sectional record, while the engine's own esr keeps up to 40 lengths (metrics.py:227). Use a cut in lengths, or winsorise. The night's variant is charged whole to the run home and none to the sectional (:62; known, 41.1).

## D. ability.py (13 columns, all in the live residual)

| name | calculation | weakness | better | verdict |
|---|---|---|---|---|
| ab_kr_var | sd^2 | a tree-identical copy of lb_kr_sd | - | drop |
| ab_kr_lo, ab_kr_hi | kr -+ sd | raw, not against the field | (lo - best rival's lo) | fix or drop |
| ab_kr_zu | (kr - mean)/sqrt(sd^2 + race var) | fine; UC 0.9955 with lb_kr_z | keep this one of the two | keep |
| ab_p_best | 200 normal draws, the SAME draws for every race, by the runner's place among rated runners in trap order (:41-76) | D1 below | quadrature | fix |
| ab_dog, ab_dog_n | career mean GSR shrunk to the population by 3 | no decay; population rather than class prior; UC 0.990 with lb_kr | drop for the filter | drop |
| ab_dt, ab_dt_z, ab_dt_gap | dog x track mean shrunk to ab_dog by 3 | GSR standards are each track's own winners, so a move to a weaker track reads as liking it | subtract the track offset fitted on dogs that move (figs within 60 days): (g - o_track) first | fix |
| ab_dt_n | count | identical to trk_runs (metrics.py:285) | - | drop |
| ab_dt_minus_dog | dt - dog | the track offset itself, as above | offset removed | fix |
| ab_dt_se | sd / sqrt(n_t + 3) | mostly n_t | - | drop |

**D1. The simulated chances depend on the trap slot.** Common random numbers across races leave the sampling error of 200 (or 400) draws as a FIXED effect of the slot. Six equal dogs should read 0.167 each; UC: ab_p_best 0.115, 0.175, 0.180, 0.175, 0.160, 0.195; et_p_fastest 0.145, 0.202, 0.170, 0.165, 0.148, 0.170; sim win_p 0.180, 0.137, 0.193, 0.167, 0.150, 0.173. Over 3,000 random synthetic races ab_p_best less the exact integral averages -0.032 in slot 1 and +0.016 in slot 6 (sd 0.017-0.023 beside it). The slot moves with vacant boxes and unrated rivals, so `trap` does not undo it cleanly. `ab_p_best` is the sixth feature by gain in the card-only softmax (artifact pit/fwd_base result_base_softmax.json, share 0.0182); its rank in the residual was not found. Exact: P_i = int phi(z) prod_{j != i} Phi((m_i + s_i z - m_j)/s_j) dz, 40-node Gauss-Hermite: deterministic, sums to 1 (UC).

## E. blocks (price model or research only; sim and wpred are in the stack)

| name | calculation | weakness | better | prior test | verdict |
|---|---|---|---|---|---|
| sim_win_p, _lead_p, _top2_p, _lost, _win_vs_best, _win_logit | 300 draws: early (0.75 mean3 + 0.25 max3) + noise 1.0, a check of up to 2 lengths by the dog in the next box, run-in noise (sim.py) | slot bias (D1); hand constants; a resolution of 1/300, so long shots tie at logit -6.4; missing input = race median; next box only | quasi-random antithetic draws, or 5,000 | sim2 (fitted) FAILED, RMSE +0.0006 (batch 53): do not refit constants again | fix the draws only |
| wp_pred_weight, _pred_change, _pred_vs_mean, _pred_vs_max, _pred_vs_min, _prev_weight, _gap_days | LightGBM on the dog's earlier weights, refitted each calendar year on the years before (wpred.py:104-113) | in December the fit is 12 months old; history starts at KEEP_FROM so `runs`, mean, max are cut at Jun 2020; gap_days = days_since | monthly walk-forward on the full engine frame | batch 9: -0.0032 | fix (low); drop gap_days |
| fb2_score, _lead_p, _rank, _crowd, _inside_faster, _lead_x_crowd | hand-weighted sum of race z-scores, softmax at 0.7 (first_bend.py) | each input is divided by the race's own sd: a field split by 0.05 or by 5 lengths gives the same lead_p (UC 0.540 both); no trap term; missing = median | conditional logit on leader: esr (lengths), break, led rate, alpha[track, trip, trap] | alone -0.00002 log-loss; bend2 is the fitted form and is live in the stack | drop for bend2 |
| sd_rate, _vs_trap, _n, _style | style x trap wins / fair, 5 fair wins of prior (style_draw.py) | BUG: the cell shrinks to 1, not to the trap's own rate, then is divided by it, so an unseen cell reads 1/trap rate (UC: 0.43 in a strong trap, 1.61 in a weak one, both should be 1); unknown style coded middle | (w + 5 r_trap)/(f + 5)/r_trap; style NaN when unknown | +0.00005 alone; -0.0004 with first_bend | fix before any reuse |
| fc_p, _logp_z, _rank, _cover | Betfair forecast price, normalised over the runners that have one | partial fields give inflated chances; proportional; history from 6 Oct 2026 only; `logp_z` is centred, not a z | only when cover = 1; power de-vig | L2: +0.00003 | keep as a later blend input |
| rr2_<47 inputs>_{z, rank, gap} (141) | inputs: lb_kr, lb_elo, lb_kr_vs_par, lb_fl3_wr, trap_bias, days_since, runs_before and gp_{nfpz, gsr, ep, lbsc, ae, mkt, bsp_mkt, rs, shape, wax}_{w3, w5, w10, car} | three forms each; sd of the rated few; rank ties | centre only: x - mean of the others, unrated filled with prior | +0.00049 (worse) on the price softmax with 30 of 47 inputs (the ordering bug, fixed 11 Nov); never read on the residual | do not add whole; see F |
| pb_0..pb_9 | hashed noise | none | - | the floor | keep |
| pit_<table> | join by race and dog | others' part | | | |

**memory.py** (memory_m, applied to price and chance): m = sum exp(-age/12) miss / (sum exp(-age/12) + 3), strictly earlier days, B 1.1856, C 1.0516, a race counts only if whole. Sound: decayed, shrunk, race-centred, a missing BSP adds nothing. Weak points: misses of older recipes are mixed with today's; one tau for all dogs. Passed: RMSE -0.0048, z -21.7 (ledger greyhound-memory-live-1117). Keep. It serves the price model only.

## F. The larger gaps
1. **The corrected estimators never reached the money model.** Decay (xtime, form), damped and trial-fed levels (ability2), linked figures (speed) and the fitted bend exist only in greyhound/pit. The residual reads the uncorrected versions. The one arm that gave it all 37 tables is unexplained (+0.002545 win, -0.001836 place; ledger greyhound-residual-batch-1217). An ENGINE-side block of about 12 corrected columns goes through the cut check and the card check already in place, and tells us whether better figures or the join made the pit gain.
2. **The residual's market memory reads wins only.** gp_bsp_ae is won - p (one bit a run); gp_nres uses the market's rank, not its price. Use every position: x = (N - pos)/(N - 1) - mean_j p_i/(p_i + p_j), p the de-biased BSP share; feature = sum w x/(sum w + K), w = exp(-age/tau), for the dog and for the trainer, then race-centred. This follows the repository's rule on the most informative outcome. p_i/(p_i + p_j) is Harville's pairwise chance: fit an exponent, since it overrates favourites for the lower places. No earlier test found on the residual (market2 changed the shrinkage on wins, price model only, -0.0001, z -0.4).
3. **Exact or tree-identical copies** in the 408, from the code and the UC: gsr_mean1 = gsr_max1 = gp_gsr_l1; gsr_mean3 = gp_gsr_m3; esr_mean1 = esr_max1; gsr_trouble_adj_mean1 = _max1; lbw_mean1 = gp_lbw_l1; lbw_mean3 = gp_lbw_m3; esr_mean3_rank = early_rank; trk_runs = ab_dt_n; lb_kr_n = ab_dog_n; lb_kr_sd = ab_kr_var. (Other pairs the synthetic frame shows, e.g. trouble/path, are artefacts of it.) With feature_fraction 0.7 copies raise a measure's odds of being drawn. Expected gain about nil; it buys speed and readable importances.

## G. Not covered
metrics.py, parity.py, hrb.py, intent.py, times.py, data.py beyond what lib, etime and ability read; the pit tables; no rerun on real data (no S3). How much each fix is worth is not known.

# engine_parity - every column of greyhound/parity.py, hrb.py, intent.py

racing² greyhound review, 24 Dec 2026. Read-only. Line numbers: checkout `scratchpad/wt`, engine code hash 296fa691e4b2 (computed locally with fastloop.code_hash; the hash of the live residual's cache).

Unit checks: `scratchpad/uc.py`, `scratchpad/dup.py`, constructed rows. They show what a formula does. They are NOT results.
Nothing here measures the value of a change. Every "better estimator" needs a ledger registration before its run.

## 1. Coverage

- Built: parity 132, hrb 64 (15 LEFT_OUT, so 49 served as features), intent 21. Total 202 served, 217 computed.
- Card-unsafe (live.py:55-71): 8 of hrb's 49 (weight 2, going 3, prize, handicap, season), 4 of intent's 21 (`ti_new_trainer*`). Parity: none.
- Barred from the residual: `gp_bsp_ae_car`, `gp_bsp_mkt_car` (sp_offset_forward.py DROP_FEATURES).
- **Read by the live residual: 130 + 41 + 17 = 188 of its 406 columns.**
- Not covered: base engine, lib, times, ability, etime, blocks, pit (others' parts). No local S3, so no fill rates on real rows; where one matters the row says "no data found".

As-of rule for everything below unless stated: dog history = DogDays, one row a dog a day, shifted a whole day (metrics.py:127-168); group history = model/lagsafe.py with LAG_UNIT "day". Both strictly before the race day. **No same-day or same-race leak was found in any of the 202 columns.** The as-of fault is in the KEY (trainer), not the clock.

## 2. The findings, in order

### engine_parity-1 The trainer look-ahead test left the trainer A/E columns in
- `greyhound-trainer-drop-1207` withheld features whose NAME contains "trainer": 17 columns, listed in run 47798559983 report.json `features.withheld` (trainer_ae, trainer_win + 3, gp_trainer30_* 3, hb_trainer* 6, hb_*_trainer 3).
- intent.py:73-86 groups by trainer in `ti_class_down_ae/_n/_lift`, `ti_class_up_*`, `ti_dist_up_*`, `ti_dist_down_*` = 12 columns with no "trainer" in the name. `ti_any` also counts new_trainer. All 13 stayed in the drop arm.
- `ti_class_down_ae` is a top-12 residual feature by gain in 3 of 6 fold-halves (run 44745244638: A 2024 172.8, B 2024 136.8, B 2025 294.3).
- So "24% of the gain is the trainer's" (+0.000241 of +0.001003) is a floor, and "the edge stands without the trainer features" was not fully tested. The win lay's deflated Sharpe on that arm was already 0.929, under 0.95 (ledger line 1456).
- The cut check cannot see this: it cuts by date, and both builds use the same later-served trainer (ledger 1039).
- Fix: rerun sp-lay-review-notrainer with an explicit list = the 17 + `ti_*_ae`, `ti_*_n`, `ti_*_lift`, `ti_any` (13 card-safe), keeping the four card-only flags `ti_class_down/up`, `ti_dist_up/down`.

### engine_parity-2 Three trainer columns mean one thing in training and another live
GBGB serves the current trainer on past runs. No dog in a same-day fetch shows two trainers (pit/core.py:142-144). So in training:
- `hb_runs_trainer` = the dog's career runs. Unit check: correlation 1.000000 with `runs_before`, same NaN pattern.
- `hb_win_trainer` = the raw career win rate, `hb_plc_trainer` = the raw career place rate: (m n + m k)/(n + k) = m.
- `hb_trainer_track_share` (hrb.py:174-176; a top-3 residual feature by gain in all 6 fold-halves, 222 to 518) = share of the FUTURE yard's runs at this track. A low share in a 2024 row can mean "this dog was later moved to a yard elsewhere". Live it means "a raider today". The trees learned the first (inference on mechanism; share of effect not measured).
From about Oct 2026 day files are read fresh, so the monthly refit mixes the two regimes more each month.
- Fix: until a trainer spell table exists, drop all trainer-keyed columns from the residual (29 + ti_any = 30). When rebuilding, use `core.trainer_at_the_time` and let the column be NaN before; the pit tables already do this (connections.py:45, cells.py:33; card-unsafe trainer cells were left out of the pit arm, so this leak is NOT the explanation of its +0.0025).

### engine_parity-3 gp_trainer30_ae counts wins no SP priced
parity.py:151: w sums every win, x sums only priced runners' SP chance. metrics.py:320 fixed exactly this for `trainer_ae` (`_won_sp`) and parity was missed.
Unit check: trainer with 2 wins, one race priced: `gp_trainer30_ae` 1.467, `trainer_ae` 1.029.
Size on real rows: no data found (share of races with no SP not measured here). Raw 2026: 93.9% of IT runners have an SP (data.py), so not zero.
- Fix: `won=df.won.where(df.sp_p_norm.notna())`. Also a 30-day hard edge with prior 3 expected wins: replace by a decayed logit effect (see 4).

### engine_parity-4 Situational lift is biased by its own shrinkage
intent.py:82, 86: situation A/E and overall A/E are each shrunk to 1 with the same 5 expected wins, then subtracted. A good yard with little situational history gets a NEGATIVE lift; a bad yard a positive one.
Unit check: overall (300+5)/(250+5) = 1.196; situation 3 wins on 2.5 expected (true ratio 1.2) = 1.067; lift = -0.129. It should be 0.
- Fix: ae_s = (W_s + k·A)/(E_s + k), A = the trainer's own shrunk A/E; lift = log ae_s - log A. With no situational data lift = 0 exactly.
- The same fault makes `ti_*_ae` mostly a sample-size reading for small yards.

### engine_parity-5 "Shrunk toward the dog's overall rate" - and that rate is raw
hrb.py:104-105, 112-113. The prior is the unshrunk career mean, which contains the same runs.
Unit check: a dog with 2 wins from 2 runs gets `hb_win_grade` = `hb_win_trap` = `hb_win_trip` = 1.000.
For lightly raced dogs all 6 win and 6 place columns equal the raw rate.
- Fix: two levels. b0 = the runner's market or field chance; p_dog = (W + k1·Σp0)/(N + k1)... as a logit effect against the SP: θ_dog = Σ w(won-p)/(Σ w p(1-p) + τ_d); θ_dog,cell = Σ_cell w(won - p·e^θ_dog)/(Σ_cell w p(1-p) + τ_c); serve the cell deviation and its sd, not five near-equal rates.

### engine_parity-6 A tie at the first sectional gives the race no leader
parity.py:92-94: rank(method="average") == 1, so two dogs tied at the hundredth are both 1.5 and `lead` = 0 for the whole field. Unit check: tied pair, lead = 0 for all six.
The tied winner then goes into `v_other` (parity.py:203), understating `gp_lead_value` - `v_other`. Tie rate on real rows: no data found.
- Fix: lead = (sectional == race min)/number tied, from the race; or a soft lead exp(-(s - min)/0.04 s).
- Also the ep/gain denominator is field-1 even when some sectionals are missing (parity.py:93-95). Use count-1 of known.

### engine_parity-7 The market record is in the wrong units for a residual on the SP
`gp_ae_*`, `gp_bsp_ae_*`, `gp_wax_*`, `gp_nres_*`, `gp_wiv` average (won - p). A 3.0 winner scores +0.67 and a 20.0 winner +0.95, but the information about a log-odds shift is p(1-p). The live model adds to log p, so the matching statistic is the one-step posterior mean of the shift:
 θ = Σ_j λ^(days_j) (won_j - p_j) / ( Σ_j λ^(days_j) p_j(1-p_j) + 1/σ² ),  sd = (Σ λ p(1-p) + 1/σ²)^(-1/2)
with p the whole-race BSP share, and Shin SP (core.debiased_probs) where the BSP is absent; λ and σ² fitted on the years before the first test fold.
29 columns (4 families x 7 windows + gp_wiv) become 2 to 3. `pit/market2.py` (gamma posterior, Shin, day decay) did NOT help the BFSP stack (batch 52, -0.0001, z -0.4). That test read RMSE of log BSP: a dog's error against the market is by construction close to orthogonal to the price. It has never been read as a REPLACEMENT in the residual, whose target is exactly this; and it was not in the pit arm's 37 tables (notes_pit_2025-01-01.json lists `market`, not `market2`).

### engine_parity-8 gp_bsp_*_car can be rechecked and probably returned
They were barred because the cache predated the BSP backfill (2018-2020 coverage 5-6% to 81-95%; ledger 1039, "to verify once the cache is rebuilt"). The cache under the same hash now reaches 6 Dec 2026 (run 47798556122), so it has been rebuilt since. No later cut-check result was found in the ledger.
Lesson: the cache hash covers code only (fastloop.py CODE_FILES), not the price tables. A data backfill silently changes a "same" cache. Add the price tables' sizes to meta.json and a check at refit.

### engine_parity-9 The newest BSP is one race day late at serve
A Betfair day file holds the racing of the day BEFORE its name (betfair_prices.py:802-803). The archive job at 22:38 UTC on 23 Dec stored the file named 23 Dec (run 51455199497 log), i.e. 22 Dec's racing; the tables are built at 03:20 UTC (source-data.yml), and the residual is served from 07:47. So yesterday's BSPs are never in at the first serve: `gp_bsp_*_l1/m3/w3/...` treat yesterday's run as unpriced, while training has it.
Hits only dogs that ran yesterday (rare; share: no data found), hence low. check_card cannot see it: both of its builds load the same later price table (live.py card_check).
Fix: fill the last days from the recorder's settled books (SP), or blank D-1 BSPs in training.

### engine_parity-10 No race-relative form of the strongest blocks
Only 5 of 105 window columns get a rank and z (parity.py:215-218). The softmax is within race, but the trees see `gp_bsp_mkt_w3` in absolute log(n p) units, so a level split mostly sorts races.
`race_rel2` already tried z/rank/gap of 47 columns: worse alone on the win model (+0.00049 log-loss, reports/greyhound_model.md:703), and helped only bundled on log BSP. So do not re-propose it as ADDED columns. What is untested: REPLACING levels by race-centred values x - mean(others) when the family is collapsed to 2 columns (finding 11).

### engine_parity-11 190 columns, about 45 pieces of information
Exact or affine copies INSIDE a race (unit check, dup.py, random data, so the match is algebra):
| Copy | Of |
|---|---|
| gp_gsr_l1, gp_gsr_m3 | gsr_mean1 = gsr_max1, gsr_mean3 |
| gp_lbw_l1, gp_lbw_m3 | lbw_mean1, lbw_mean3 |
| gp_proj_ep, gp_proj_ep_gap | gp_ep_w5 (NaN set to 0.5) |
| gp_lead_comp | gp_lead_rate (sum less own) |
| hb_age_vs_youngest, hb_age_vs_oldest | age_months, and each other |
| hb_field_won_lr, hb_field_placed_lr | -won_mean1 == 1, -placed2_mean1 == 1 (sum less own) |
| hb_field_cd_winners, hb_field_track_winners, hb_field_ran_30d | minus the dog's own flag |
| hb_runs_trainer / hb_win_trainer | runs_before / career win rate (training only) |
| ti_class_up/down, ti_dist_up/down | sign of grade_change, dist_change |
| gp_rating_vs_rs | race-centred gsr_ewm x n/(n-1) (r 0.9998) |
| gp_wax_l1, gp_wax_m3 | won_mean1, won_mean3 (r 0.9995) |
| gp_nfpz_l1, _m3 | -position_mean1, _mean3 (r 0.992) |
Race-constant (can only act as interactions): gp_leader_clarity, gp_n_pace, gp_lead_value, hb_hour, hb_race_number, hb_weekday, hb_month, hb_handicap, hb_prize_1st.
With feature_fraction 0.7 and 15 leaves, copies dilute the draw and make single-seed fits unstable (gain by seed 0.000055 to 0.000510 in the 2024 fold, ledger 1042). Pruning is a variance test, not a hope of new signal.
Collapse per measure to: day-decayed shrunk level, last run, and n_eff; race-centre the level.
 level = (Σ λ^(d_j) x_j + κ·μ_grade)/(Σ λ^(d_j) + κ).
Caution on record: dropping kf_, et_, tn_ once gave back two thirds of the xtime gain (batch 23). Replace in one arm, do not simply drop.

### engine_parity-12 `ti_any` reads a card-unsafe situation
intent.py:87 sums all five situations, including new_trainer, which live.py:63 bars. On the card the trainer is the last run's (card.py), so it can never be 1 live. In training it appears only since the day files are read fresh, so it grows with each monthly refit. Fix: sum the four card-safe ones, or drop (it is their sum).

### Smaller notes
- `gp_shape` cells (track x trip x 4 early positions x 3 paces, all-time mean, 20 races minimum) are unshrunk and never forget; no trap in the cell. Shrink to the pooled early-position x pace value, or drop: r 0.996 with gp_nfpz_l1 on random data where shape has no real effect.
- Trainer or sire missing is a GROUP for lagsafe (dropna=False) but NaN for `_trainer_30d` / hb 7 and 14 days: inconsistent.
- `ti_*_n`, `hb_trainer_track_share`'s denominator and every `_car` start in 2018 and grow with the calendar: a 2027 row is outside the range the trees split on. Use a 365-day decayed count.
- `field` is in the wax and mkt formulas; card field = the runners listed at serve. A later non-runner changes it; first serve wins.
- `hb_h2h_*` counts position order, no margins, no decay, prior 1 win in 2. h2h helped the win model when added (+0.00015 worse without it, greyhound_model.md:262). A pair margin table (dyad) failed its bar (z -1.9, batch 26).

## 3. Column table

"Before race" = as-of cut verified strictly before the race day.

### parity.py - windowed measures (105 columns: prefix gp_, suffixes _car _l1 _m3 _m5 _w3 _w5 _w10)
Windows (parity.py:123-144): car = mean of all earlier dog-days since 2018; l1 last; m3/m5 plain mean of last 3/5 rows; w3/w5/w10 weights k..1; unknown run keeps its slot, adds nothing. No shrinkage, no n, no days.

| Name | Calculation | Before race | Sample, missing | Weakness | Better | Combine/drop | Verdict |
|---|---|---|---|---|---|---|---|
| gp_nfpz_{7} | (N+1-2P)/(3√((N+1)/(3(N-1)))(N-1)), :88 | yes | raw mean; DNF NaN | opponents' strength ignored; DNF hidden | position less the position expected from the SP order's Plackett-Luce | gp_nres, position_mean* | merge |
| gp_wax_{7} | won - 1/N, :89 | yes | raw; one run = ±1 | tiny information; same as win rate | θ of finding 7 with p | gp_wiv, won_mean*, hb_win_trainer | drop |
| gp_lbw_{7} | lengths behind winner, cap 15, :119 | yes | raw | l1, m3 copy the engine; one runaway winner moves the field | lbsc | lbw_mean1/3 | drop |
| gp_lbsc_{7} | race mean lbw - own, :90 | yes | raw; an unknown margin moves the mean | margins skewed; lengths differ by trip; no opposition strength. gp_lbsc_l1 is a top-12 residual feature | sqrt or trip-scaled margin (÷ distance) + strength of field, decayed | keep as the ONE margin family | fix |
| gp_gsr_{7} | speed rating, lengths at 0.08 s, :119 | yes | raw | l1, m3 exact copies; unit differs by trip | percent of standard; decayed shrunk level | gsr_mean*, gsr_ewm, tn_, et_ | merge |
| gp_ep_{7} | (sectional rank - 1)/(N-1), :93 | yes | raw | rank, not time; field quality; denominator with missing sectionals | esr (time) shrunk to trap and grade | esr_mean*, gp_proj_ep | merge |
| gp_lead_{7} | sectional rank == 1, :94 | yes | raw 0/1 | ties give no leader (finding 6) | share of ties or soft lead | gp_lead_rate | fix |
| gp_gain_{7} | (sectional rank - P)/(N-1), :95 | yes | raw | bounded by early position: a leader can only lose places | finish given early position = gp_shape | gp_shape, fsr | drop |
| gp_shape_{7} | nfp - mean nfp of (track, trip, early band, pace band), :98-106 | yes; cell means of earlier days, min 20 races | cells raw, all time | no trap, no decay, 0.75-length hard pace cuts | shrink cells; continuous pace | gp_gain, gp_nfpz | fix |
| gp_mkt_{7} | log(N · proportional SP), :108 | yes | NaN unpriced | favourite-longshot bias; partial books normalised as whole | log(N · Shin p), whole races | gp_bsp_mkt (prefer) | merge |
| gp_ae_{7} | won - proportional SP, :109 | yes | raw | habitual long shots read low | θ, finding 7 | gp_bsp_ae, dog_ae6 | drop |
| gp_nres_{7} | nfp - nfp implied by market position, :110-111 | yes | NaN without position | market RANK throws away the price gap | position less SP-implied expected position | gp_nfpz, ae | merge |
| gp_bsp_ae_{7} (_car barred) | won - BSP share, whole races, :112 | yes; D-1 missing live (finding 9) | NaN unpriced | variance; no decay | θ and sd | becomes the ONE family | fix |
| gp_bsp_mkt_{7} (_car barred) | log(N · BSP share), :113 | yes; as above | NaN unpriced | opponents of that day not adjusted | log share - mean log share of rivals' ratings (figs market rating exists in pit) | gp_mkt | keep l1, w5; merge rest |
| gp_rs_{7} | mean of rivals' pre-race gsr_ewm in past races, :115-117 | yes | raw | unit gsr (track-tied); ignores spread | linked percent | gp_rs_vs_past | keep w5 only |

### parity.py - single columns (27)

| Name | Calculation | Before race | Sample, missing | Weakness | Better | Combine/drop | Verdict |
|---|---|---|---|---|---|---|---|
| gp_wiv | (wins+0.5)/(Σ1/N+0.5), :183 | yes | weak prior: 1 win in 1 = 2.25 | as wax | θ | gp_wax_car (r 0.9998 in a race) | drop |
| gp_proj_ep | ep_w5, NaN = 0.5, :185 | yes | **NaN set to a real value** | unknown looks mid-pack | keep NaN; feed trap and trials prior | gp_ep_w5 | drop |
| gp_proj_ep_rank, _gap | rank, less race best, :190-195 | yes | inherits 0.5 | gap = affine copy in race | rank of esr level | early_rank | merge |
| gp_leader_clarity, gp_n_pace | second less best; count < 0.3, :196-197 | yes | inherits 0.5 | race-constant; hard 0.3 | entropy of lead shares | - | merge |
| gp_lead_rate | (lead_car·n + 3/N)/(n+3), :187 | yes | shrunk (the one good example) | tie bug; trap ignored; no decay | logit with trap and esr | gp_lead_car | fix |
| gp_lead_share, gp_lead_comp | share; sum less own, :199-200 | yes | - | comp = copy in race; share of independent rates, not P(first) | softmax of fitted lead score | gp_lead_rate | keep share, drop comp |
| gp_lead_value | win rate of leaders at track and trip, all time, :204 | yes, min 20 races | raw | race-constant; never forgets; tie bug | shrunk to trip band, 1-year decay | gp_pos_value | merge |
| gp_pos_value | share·v_lead + (1-share)·v_other, :207 | yes | - | fine idea, on tied leads | same on fixed inputs | - | keep, fix |
| gp_rs_today | rivals' mean gsr_ewm, :209 | yes | unrated rivals left out silently | mostly -own rating in race | - | gp_rating_vs_rs | drop |
| gp_rating_vs_rs | gsr_ewm - rs, :210 | yes | - | = race-centred gsr_ewm | - | gsr_ewm_z | merge |
| gp_rs_vs_past | rs_today - rs_w5, :211 | yes | - | gsr units; the strongest win-model feature (5.6% of gain, run fwd_base result json) | linked percent, decayed | grade_change | keep, fix unit |
| gp_trainer30_runs, _win | 30-day count; (w+1)/(n+6), :147-160 | clock yes, **KEY no** | prior 1 in 6 | hard window; look-ahead key; field size | decayed θ by true trainer | hb_trainer7/14 | drop until key fixed |
| gp_trainer30_ae | (w+3)/(x+3), :160 | clock yes, **KEY no** | **wins unpriced counted** | finding 3; proportional SP | as above | trainer_ae | fix/drop |
| gp_nfpz_w5_, gp_shape_w5_, gp_gain_w5_, gp_nres_w5_, gp_bsp_ae_w10_ × rank, z (10) | rank; z by race sd, :215-218 | yes | NaN stays | z by the race's own sd inflates level fields | x - mean of rivals, fixed scale | their families | keep nfpz, bsp_ae; drop 6 |

### hrb.py - served (49)

| Name | Calculation | Before race | Sample, missing | Weakness | Better | Combine/drop | Verdict |
|---|---|---|---|---|---|---|---|
| hb_win_/hb_plc_ × grade, trap, trip, band (8) | (m·n + overall·5)/(n+5), :108-113 | yes | prior is raw career rate | finding 5; grade key crosses tracks; trip key in metres | two-level θ | one deviation each | fix |
| hb_runs_ × grade, trap, trip, band (4) | count, :114 | yes | - | trip and band close to runs_before; runs_grade is a top-12 residual feature in the 2024 folds | decayed count; share of runs | - | keep grade, trap |
| hb_win_/plc_/runs_going (3) | sign(going) key, NaN = 0, :107 | card-unsafe | going NaN handled as "normal" | sign of 1/100 s is noise | - | - | stay off |
| hb_win_/plc_/runs_trainer (3) | dog x trainer, :110 | **KEY no** | - | training = career rate and runs (finding 2) | - | runs_before | drop |
| hb_weight_vs_max, _min | :148-149 | card-unsafe | - | - | - | - | stay off |
| hb_trainer7_runs/_win, hb_trainer14_runs/_win (4) | rolling days, (w+1)/(n+6), :161-171 | **KEY no** | prior 1/6 | nested in 30 days; no market expectation | one decayed θ | gp_trainer30 | drop |
| hb_trainer_track_win | shrunk k=30 to trainer's raw rate, :173 | **KEY no** | ok | win rate, not against SP | θ_trainer,track | trainer_ae | drop until key fixed |
| hb_trainer_track_share | runs here / all runs, :174-176 | **KEY no** | none: 1 run = 1.0 | finding 2; all time | 180-day share, (n_here + k·p)/(n + k) | - | drop until key fixed |
| hb_hour, hb_race_number, hb_weekday, hb_month (4) | race facts, :183-186 | on card | - | race-constant; month with under 6 seasons invites memory; hour and race number overlap | BAGS or evening flag; minutes since first race | - | keep hour; drop month |
| hb_prize_1st, hb_handicap | :187-189 | card-unsafe | - | handicap is known from class HP; is_handicap already holds it | - | is_handicap | stay off |
| hb_age_vs_youngest, _oldest | :192-193 | static; 0.94-0.99 card agreement (debutant rivals) | NaN rivals ignored | copies of age inside a race | age less mean of rivals | age_months | keep one |
| hb_birth_month | :195 | static | - | weak; 12 raw levels | - | age | drop |
| hb_days_since_season | :199 | card-unsafe (current season served) | - | look-ahead, known | pit cycle table (failed, z -1.0, batch 26) | - | stay off |
| hb_field_cd_winners, _track_winners, _won_lr, _placed_lr, _ran_30d (5) | sum of rivals' flags, :200-209 | yes | **NaN handled as 0** (:201-206) | in-race copy of own flag; cd_runs counts gsr rows, cd_win counts won rows | - | own flags | drop |
| hb_days_since_rank | :210 | yes | NaN stays | ok | log(1+days) less rivals' mean | days_since | keep |
| hb_win_grade_rank | rank of hb_win_grade, :211 | yes | inherits finding 5: a 1-from-1 dog ranks first | - | rank of posterior mean | - | fix |
| hb_h2h_meetings, _ahead, _rate, _net, _opponents_met, _rate_rank (6) | pairs self-join, :70-90, :214 | yes, cumsum less own day | (a+1)/(m+2) | order only; no margin, decay or trap; net = 2a - m | Σλ^d·margin/(Σλ^d + κ) over pairs | net from ahead and meetings | keep rate, meetings, rank; drop ahead, net, opponents_met |

LEFT_OUT, computed but never a feature (15: best_grade_run, best_grade_won, grade_vs_best_run, grade_vs_best_won, grade_vs_last_win, max_dist_won, trip_vs_max_won, days_since_win, runs_since_win, days_since_track_win, days_since_cd_win, best_gsr10, sire_band_win, dam_win, owner_win; :34-38): as-of cut fine for the first 13; owner_win has the current-owner look-ahead. Still built on every serve. Verdict: stop computing at the next cache change (any edit forces a new hash).

### intent.py (21)

| Name | Calculation | Before race | Sample, missing | Weakness | Better | Combine/drop | Verdict |
|---|---|---|---|---|---|---|---|
| ti_class_down, ti_class_up | grade against last day, same ladder, :55-57 | card | NaN debut | sign of grade_change | - | grade_change | drop |
| ti_dist_up, ti_dist_down | ±1 m, :58-59 | card | NaN debut | a 5 m move counts as a trip change (another track's marking) | log(d/d_prev), 5% threshold | dist_change | merge |
| ti_{class_down, class_up, dist_up, dist_down}_ae (4) | (W+5)/(E+5), trainer's runs in the situation, :78-84 | clock yes, **KEY no** | shrinks to 1, not to the trainer | findings 1, 4; proportional SP; all time | (W+kA)/(E+k), decayed, true trainer | trainer_ae | fix; drop until key fixed |
| ti_*_n (4) | count, :80 | **KEY no** | - | grows with the calendar; r 0.98 with each other in the unit check | log decayed count, one column | - | drop 3 |
| ti_*_lift (4) | flag x (ae - overall), :86 | **KEY no** | biased by shrinkage | finding 4; 0 whenever the flag is 0, NaN for debut | log ratio on hierarchical prior | sum to one column "lift of today's situation" | fix |
| ti_new_trainer, _ae, _n, _lift (4) | :60 | card-unsafe | - | always 0 on the card | today's trainer from Betfair's catalogue (card.py _bf_trainer) against the last run's | - | stay off |
| ti_any | sum of 5 flags, :87 | card, **includes a card-unsafe flag** | - | finding 12 | - | - | drop |

## 4. Proposed tests (each needs its own ledger line first)
1. **T1 trainer list, evaluation only**: residual study, same folds and 20 seeds, arm "true_notrainer" = less the 30 trainer-keyed columns. Read the gain over the BSP, lay_bottom10 and its deflated Sharpe. Decides whether the monthly refit should lose them now.
2. **T2 fixes** (a rebuild, one hash): findings 3, 4, 5, 6, 12 together against the current recipe.
3. **T3 collapse**: the 29 market-record columns replaced by θ, sd; the other eleven window families replaced by {decayed level less rivals, last, n_eff}. Pass = win gain not worse than current with a lower spread by seed, as finding 11 is about variance.
4. **T4 cut check** again on the present cache to settle gp_bsp_*_car.
A new engine hash invalidates the pit tables' `stale` check and the frozen residual's serve reads the new columns under old names: build the fixes under NEW column names (`gp2_`, `ti2_`) so the frozen model's inputs do not move.

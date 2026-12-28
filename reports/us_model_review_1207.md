# US model review - 7 December 2026

Built by a 15-agent review (6 readers, 4 design panels, 3 verification lenses, synthesis and a completeness critic). The critic's corrections are applied below. Nothing was edited, dispatched or sent to Betfair to write it.

## 1. The verdict

- **Data:** We hold 14 years of Betfair BSP (2.33m runners) and 15 months of HRN cards, but no full-field form. HRN ranks the first four only. The Cramer full PP PDFs on disk (18,646 PP lines) do carry calls with beaten lengths, weight, equipment, medication, foaling date and sex, but nothing parses them and supply is by hand. Three cheap fixes sit in our own stores: the HRN also-ran list order (UNVERIFIED: us/form_history.py:5-17 assumes it is not finishing order), each runner's next-card "(last)" figure, and the winner's final time printed on HRN evening pages.
- **Features:** About 30 UK families port DIRECT and about 35 as PROXY. About 25 are BLOCKED, mainly by comments, margins and OR. The direct ports are mostly market memory, and M0 has already shown that adds nothing beside BSP (us-bsp-model-1202). The new work should target residuals against the market (trainer and connection A-E, intent angles), not more public form.
- **Models:** The BSP is fair, with beta 0.9959-0.9993 (us-ml-benter-1205, us-benter-hrnform-1205). M2 passes on error against BSP (0.3966 vs line 0.4148, us-m2-2026-1205), but it under-uses the line. Every Benter read has failed or come back null. Benter (1994) shows the same pattern: on the same 2,313-race sample, tipster-type public information added +0.0002 pseudo-R2 beside the market while his fundamental model added +0.0090.
- **Execution:** This is where the money is lost. On 3 Dec the picks made +0.69 at BSP and -70.31 at the prices we took (5% market net, 91 bets). Best back sits a median 0.92 of BSP at T-2. Scheduled T-2 is about 6 minutes before the real off, because US races turn a median 4.49 minutes late (reports/us_latebook_1205.md:64).
- **Staking:** There is no edge to size. Three live days lost GBP234.34 on about GBP1,397 staked (-16.8%, live1204-1206.log). Stakes should stay at a GBP2 tracking stake at BSP behind a written stop rule. Kelly sizing is parked until a Benter pass.
- **Order of work:** First stop the bleed (sp mode, the cap fix, confirm commission, guard rails). Second, build an honest research harness. Third, test and build the cheap data fixes. Fourth, test residual-vs-market blocks against the price we actually bet at.

## 2. Data

### What we hold

| Asset | Coverage | Join | Gaps |
|---|---|---|---|
| Betfair US BSP targets (S3 sources/us/bsp_targets.parquet) | 2,378,661 rows, 2012-09-18 to 2026-12-02, 208 track spellings (ledger us-hrn-census-1204) | date + track map + race + normalised name; no cloth number on any US row (us_panel_counts_run47330966867.json: 0 of 6,359) | Win market only, winner flag only. Harness and QH rows mixed in (us/breed.py filters them). MORNINGWAP is void (us-morningwap-check-1202). Fill rates of IPMIN/PPWAP by year are unknown |
| Betfair Historic BASIC | 71,212 US WIN markets, date range as us_census_run47327060550.json states it (Dec 2023 - Oct 2026; an earlier note said Jan 2024 - Sep 2026, to be rechecked); LTP at T-1 on 80.1% of rows, T-60 on 11.2% (us_census_run47327060550.json) | market_id | Last traded price only; no volume, no book. The bundle is truncated at 4 Oct 2026 |
| Exchange Stream US | From 3 Dec 2026; complete 82.4% / 98.84% / 93.68% / 98.55% on 3-6 Dec | market_id + selection_id; the catalogue carries cloth, trainer and jockey | Nothing exists before 3 Dec. Only 2 of 4 nights clear 98%, and none clears the 99% bar the 4 Dec review set for an execution replay (us_model_review_1204.md:120), which gates #11 and #12 |
| HRN entries-results (S3 sqlite) | 232,469 result rows and 282,966 entry rows, 2025-09-06 to 2026-12-03, 33 slugs | 2026 race join 0.8841, name match 0.9994 (us-benter-hrnform-1205 counts) | Finish order printed for the top four only. Speed figure on 48.69% of rows (91.2% of placed). 10,954 of 14,547 page rows have no body. Missing slugs drop 2,302 races in 2026 |
| HRN Power Picks | Daily; local 2,616 rows 15 Nov - 7 Dec | Panel joined 176 of 445 races (0.3955) | Covers the top four picks only |
| Cramer PP summary (hrn_cramer.csv) | 2,073 rows, 17 tracks, 1-4 Dec | date + track + race + program | Arrives by hand; no fetcher |
| Cramer PP body (unparsed) | 18,646 PP lines, 2022-05-19 to 2026-12-03, from 28 track-day PDFs | Card + program | The PDFs exist only in the scratchpad. Supply depends on the subscription answer |
| DRF results sqlite | 10,988 races, 14 Jun - 14 Sep 2026, 63 tracks | Joins Betfair on 57.1% of races (us-benter-drf-v2) | Top three runners only; Beyer null on 94.4%. Ingest has failed with HTTP 403 since 15 Sep |
| HRN side reports (winchell parsed) | Pace 643 rows, post bias 2,603, first-timers 543 (from 21-29 Nov) | track + date + race + program | Under 3 weeks of history; arrive as manual PDFs |
| Pedigree / sales (HorseRacesBackend, winchell-analytics) | 160,552 USA-foaled horses; 10,960 sale lots | name + sire + foaling year | Undated career snapshot, so horse-level use leaks. The sales file has no price column |

### What to source or parse next, in order

1. **HRN also-ran order.** UNVERIFIED. No stored check backs it, and us/form_history.py treats the also-ran list as unordered. Test it on the DRF overlap first (us-hrn-order-check-1207).
2. **Each runner's next-card "(last)" HRN figure.** This fills the also-ran figure gap. Every value must carry an available_from timestamp. We still have to run the morning-vs-evening leak check on all 17 track-days held both ways. The comment at us/hrn_feed.py:97 claims the opposite of our one-day evidence (82 of 82 the same).
3. **Fields on stored HRN pages that nothing reads yet:** winner fractions and final time (74 of 75 races in the 18 Nov snapshot), winner age and sex, owner and breeder.
4. **Stream catalogue cloth map from 3 Dec.** This gives a program-number join.
5. **Column audit of the Betfair price files by year** (IPMIN, IPMAX, PPWAP, volumes), with a timing check.
6. **Missing HRN slugs:** Belmont At The Big A (14,372 Betfair rows), Canterbury, Fort Erie, Belterra, Emerald. This is an outward fetch, so it needs the owner's go-ahead.
7. **Cramer full PP body parser.** Only worth building if daily supply is settled (owner question).
8. **Paid chart feed (Equibase or Brisnet).** This is the only route to full-field margins, calls, weights and equipment. It spends money, so the owner decides.

## 3. Features

### UK-to-US translation map

The "In US model" column refers to M0 (au/features.py), M2 (+ morning line) and the HRN form block (us/form_features.py, read only as a failed Benter stage).

| UK family (source) | Status | US inputs | In US model |
|---|---|---|---|
| NFP, RB, FSARB, EXP_NFP, form_slope, nfp_z (custom_metrics 454-506, 1029-1062, 1359-1404) | PROXY, DIRECT if the also-ran order holds | HRN top four + also-ran order; DRF full order Jun-Sep | Partly: fin_last uses the midpoint, in the form block only |
| WIV, WAX, WOA, CWO, career win/place rates (508-563, 1406-1439) | DIRECT (horse); DIRECT via HRN (trainer/jockey) | Betfair won + N; HRN trainer/jockey | Yes: h_wins, h_wr, h_wins5 in M0; tr_wr/jk_wr in the form block |
| ORR2, PFD, OFS, market rank residual (565-606, 733-759, 802-828, 1064-1114) | DIRECT | bsp, N | Yes: M0's h_*_lp, h_ae*, mrank |
| EPF family, racepace, pace engine, race_shape, pace_v2, shape_form (most) | PROXY via Cramer PP calls, else BLOCKED | Cramer PP call positions and beaten lengths (unparsed, hand supply) | No |
| FSS field-size stability (673-698) | DIRECT | Declared field | No |
| FCS, Race_avgOR, or_trajectory, at_weights, handicap_angles, or_clean | PROXY / BLOCKED | Claim price, purse, class family, Cramer pars | No |
| WPMRF, PMW, placement (761-800) | PROXY | HRN purse_usd, claim_price_usd | No (parsed but unused) |
| DSLR, freshness_features | DIRECT | Betfair dates 2012+, HRN trainer, Cramer DSLR | Partly: h_days, h_prev_days |
| LRP scores, trainer/jockey windows 14d/30d (874-911, 2024-2082) | DIRECT via HRN | HRN top-3 positions, jockey, trainer | No |
| Course / distance / going experience, preferred distance/going (1116-1330) | PROXY | Betfair distance, HRN surface; DRF condition Jun-Sep only | Partly: h_dist_*, h_track_*, dist_change |
| Class number and class moves (1196-1233) | PROXY | HRN class, claim price, purse | Partly: family_code (no direction) |
| Draw, draw_curve, draw engine, sf_draw_ae | DIRECT (pp) / PROXY (outcome as won - p_norm) | HRN pp | No (pp is read then dropped) |
| Weight carried (1441-1470), headgear, gear, Lasix, it_gelded | PROXY via Cramer PP lines | Cramer weight, (b), medication; DRF weight for top three | No |
| Sire rates and aptitude, sire_windows, pedigree_market | DIRECT / PROXY (sire level) | HRN sire, crop-lagged backend file | No |
| Damsire, dam_line, pedigree_bayes dam parts, sales | PROXY (damsire AEI on Cramer) / BLOCKED (dam line, sale prices) | Cramer damsire AEI | No |
| RSR, time_figure, expected_time, perf_figures, kalman | PROXY | HRN speed, Beyer (top three), winner final time | Partly: spd_last_z, spd_best3_z, not par-adjusted |
| LB, lbs, lbsc, collateral, form_lines_close, nbl_rating, rank_fix LB | BLOCKED | No margins on disk | No |
| Surface runs and switches (1869-1913) | DIRECT | HRN header surface | Partly: surf_switch in the form block; not in M0 |
| Intent angles (intent_features) | DIRECT / PROXY for 7 of 8 angles | Trainer change, claims, surface switch, claim drop, layoff, debut | No |
| market_features (steam, ip_low, range, GK vol), inrunning, market_rating | DIRECT, subject to the column audit | IPMIN/IPMAX/PPWAP where filled | No (market_rating's rival adjustment is not in M0) |
| Same-day morning market | DIRECT on the stream from 3 Dec only | Stream ladder | No (M1 void) |
| bookings, connection_windows, connections_rating, quant, public_r2 | DIRECT on ae; PROXY on NFP | HRN trainer/jockey + BSP | No |
| form_lines, form_lines_ab, head_to_head(_x), future_form, form_uplift | DIRECT (wins) / PROXY (order) | Betfair names for all runners | No |
| mm_ratings (Plackett-Luce), elo | PROXY | HRN top four order | No |
| comments, faller_exit, jumps_form, sectionals, tf_pace | BLOCKED / not applicable | none | No |
| travel | PROXY | Needs a US track coordinate table | No |
| placebo | DIRECT | none | No; should go into the harness |
| Context: age, sex, headgear, jockey's claim, OR fields | PROXY (age, sex via Cramer header and HRN winner line) / BLOCKED (OR) | Cramer, HRN | No |
| Race-level career aggregates RACE_RB/WIV/NFP/WOA, LR_RACE_* (968-994); run-count windows LR3/5/10COUNT, CIL (996-1027) | DIRECT | Betfair names 2012+ | No |
| debut_market, debut | DIRECT | Betfair career runs + HRN trainer | No (M0 is blind on first-timers) |
| market_history (line vs BSP spread), market_rating_cond, forgiveness, schedule_strength (market parts) | DIRECT | HRN line, BSP | No |
| seasonal (sn_tr_ae), stable counts (rank by line for OR) | DIRECT / PROXY | Betfair 2012+, HRN trainer | No |
| financial_features, closed_form, form_state, form_variants, shrunk_rates, exposure, improvement, career_before | DIRECT / PROXY | Betfair history; HRN order | No |
| Within-race ranks (2084-2191), race_relative | DIRECT | any column | Yes: M0's r_*, c_* |
| Reusable by import: model/price_calibration.py, model/calibration.py, model/connections.py | - | - | Not yet cited in us/ |
| US-only: morning line, Cramer PSR and pars, Beyer, claim price, purse, tote pays | DIRECT | HRN, Cramer, DRF | Morning line in M2 only |

### New US feature blocks (at most 10 columns each)

Each block is tested against the market first. A block is read once, in the batch, with a placebo of the same width.

| Block | Columns | Basis | Priority |
|---|---|---|---|
| CON-INT (merges I19, I22 and the class-drop flags from I18) | tr_ae_l100, tr_ae_30d, tr_surface_ae, jk_ae_l100, tj_pair_ae, jk_upgrade, it_ae_layoff, it_ae_surface_switch, it_ae_claim_drop, it_ae_new_trainer | won - p_norm, decayed and shrunk (model.shrinkage, intent machinery by import) | First |
| SPD (I16, after I2 and I4) | spd_last_adj, spd_best3_adj, spd_mean4_adj, spd_vs_today_par, spd_placed_rate, spd_last_unplaced, var_last, spd_slope5 | Lag-safe pars + daily variant from winner times | Second; read as a Benter residual only |
| FORM-NFP (I27, only if I1 passes) | fw_nres_w5, fw_plc_w5, fw_win_car, nfp_z_w5, pl_rating, pl_rating_sd, elo_win, form_slope5, exact_share5 | Order residual against market rank | Conditional |
| HAZ (I29) | haz_p_norm, haz_vs_market, haz_days_since_win | Discrete hazard fitted on 2012-2020 | Cheap side read |
| SIRE (I23, crop-lagged) | sire_surf_ae, sire_debut_ae, sire_turf_prior, sire_dist_gap, sire_n_eff, surf_runs_today | Debut and surface-switch runners only | Parked until the AW meaning is verified |
| PACE (I26) | esp_mean3, esp_rank, p_lead, shape_exp_leaders, shape_p_contested, lone_speed, esp_x_inside_dirt_sprint, hrn_pace_leader, hrn_lead_prob | Cramer PP calls | Blocked on supply |

## 4. Models

- **Targets.** (a) logit p_norm against BSP, used for forecasting and as a nowcast input. (b) Winners, through a Benter second stage beside the price at decision time. (b) is the only target that can make money. A pass on (a) alone is a better forecast, not an edge.
- **Families to compare.**
  - M2-offset: the per-track calibrated line as init_score, trees fitted on HRN thoroughbred rows only (I34, I35).
  - The BSP nowcast on the stream: a small ridge on best back, best lay, spn, spf, traded volume and minutes to the expected turn (I49).
  - A boosted Benter stage: LightGBM binary with init_score = log p_ref and shallow trees (I37). It takes residual-vs-market inputs only, and no BSP-derived feature.
  - The race-softmax objective and the model pool are parked. Both improve forecasters that have no edge.
- **Calibration.** M0 is compressed against BSP (bias -0.79 under 2.0, +1.57 at 55+) but slightly over-dispersed against winners (top decile 0.3181 predicted vs 0.2940 won; us_scorecard_1204.md). Any calibration must be fitted on outcomes or per race, never stretched to match BSP. It is deferred until a block passes.
- **Benter test.** The second stage runs beside the decision price, not only BSP (I43). Report a, its se, delta log loss and delta pseudo-R2. Fix n in advance from the se in us-ml-benter-1205's read JSON. A rule then needs us/gate.py DSR >= 0.95, counting all trials (286+ plus the 150 contest variants).
- **Code gaps.** us/model.py:293-300 refuses --thoroughbred-only for M2, so the M2-offset on thoroughbred rows needs that change. The HRN form block has never been read as a BSP forecast (us-m4-hrn-form, 4 Dec roadmap item 11), and its window starts 6 Feb 2026, leaving 76,841 result rows from 6 Sep 2025 unused. Track and family codes are ordinal integers (au/features.py:124-126) and should be categorical. Training is equal-weighted per runner while the headline metric is p_norm-weighted: add a weight=p_norm arm.
- **Morning line beside the BSP.** The only US interval that excludes zero (alpha -0.103, 90% CI -1.42 to -0.23 mnats, us-ml-benter-1205). Decision: no single-arm rule from it now, since the coefficient is negative and was read once; it is carried into #13 as an input.
- **Validation.**
  - Monthly expanding refits with a 1-day purge, and inner folds (the last 3 months of each fit window) for any tuning or early stopping (I33).
  - It must reproduce M0's 0.7235 / 0.5671 to 4 dp before anything else reads through it.
  - Holm or BH correction across both the M-model and the Benter reads in a batch.
  - Two placebos: pure noise (model/blocks/placebo.py) and shuffled-date real features.
  - Fix the final-field look-ahead (item 19) before any morning read. Before 3 Dec the declared field is only an evening-flag proxy.
- **Hold-out.** The brief asks for Dec 2026 onward untouched. 1-7 Dec has already been looked at (live reviews, panel and stream reads, bsp_targets to 2 Dec). So the lockbox should start on the registration date (8 Dec or later), and 1-7 Dec should be treated as burned. This is decision 4 below.

## 5. Execution and staking

**Expectations.** Benter puts a syndicate's profit ceiling at 0.25-0.5% of turnover (1.5% at most in small pools). Betfair's Expert Fee is 20% on GBP25k-100k profit and 40% above. The UK live config uses 2% commission against the US working 5% (trading/config_live.json; us/config.py:33-36).

**Costs measured**

| Measure | Value | Source |
|---|---|---|
| 3 live days | -87.98, -96.81, -49.55; GBP234.34 lost on about GBP1,397 staked (-16.8%) | scratchpad live1204/1205/1206.log; us/review/bets_2026-12-03.csv |
| 3 Dec picks, ledger basis | +0.69 at BSP vs -70.31 taken (5% market net, 91 bets) | task context, us-b2l-stream-1203 |
| 3 Dec at GBP5, review basis | +6.74 at BSP vs -66.38 taken; taken/BSP median 0.7627; 23.16% beat BSP | rv1203/us_review.json |
| All runners, best back / BSP | 0.64 at T-30, 0.9014 at T-5, 0.92 at T-2; mean CLV at T-2 -6.64% | rv1203/us_review.json |
| Lateness | Turn a median 4.49 min after the scheduled off (67,817 markets) | reports/us_latebook_1205.md:64 |
| Thin best back | 14 of 116 at GBP5 (4 Dec) and 3 of 116 at GBP2 (5 Dec) fell back to BSP | live1204/1205.log |
| Commission | 5% working figure, NOT CONFIRMED | us/config.py:33-36 |

**Design to adopt**
- Make sp mode (MARKET_ON_CLOSE back) the live default. The MOC body was accepted live 17 times through the take fallback.
- Hold the 30-1 cap on best back, spn and spf together. Set LIMIT persistence to LAPSE.
- Turn hardening on so that moved post times are followed.
- A maker order with MOC fallback, or a take-vs-SP router, waits on a stream nowcast that beats spn/spf and the 0.206 LTP baseline, and on the maker markout census.

**Sizing rule.** Level GBP2 at BSP as a tracking stake. Fractional race Kelly (trading/staking.race_kelly by import, fraction 0.25) is built only after a Benter pass. It would be clipped by the capacity table and a per-race cap.

**Limits.** Route every bet through desk/risk.RiskKernel with a per-market worst case, a daily loss stop, a stale-book block and a ledger-write check. Today MAX_DAY_STAKE is None and the strategy is stage "legacy". The owner sets the figures before seeing any dry run.

**Paper-to-live gate (I55)**
- Stages: paper, then live tracking at the BSP, then sized.
- Promote only if the us-benter-hrn-psr-1205 panel passes at 2,000/3,000 races AND the settled daily P&L at BSP passes us/gate.py.
- Stop (back to paper) if the panel fails, if the 30-day settled P&L at BSP has a 90% day-bootstrap upper bound below 0, or if the day-loss stop fires on 3 of 10 days.

## 6. Ranked plan (top 15 after merges and critic fixes)

### NOW (data in hand)

| # | Idea (merged) | Build | Data | Registered test | Effort | Main caveat |
|---|---|---|---|---|---|---|
| 1 | sp default + cap fix + defects (I44, I45, hardening from I46) | us/sp_verify.py; cap_ok on best back/spn/spf; LAPSE; fix OUR_STAKE, sync size, duplicate return, refs docstring | S3 bets_bsp 4-5 Dec, stream | Reconciliation: 17 of 17 MOC fills at BSP; unit tests; "no order sent when any price > 31", with post-decision drift counted. Forward us-sp-vs-take-1205 at 30 days | S | Removes cost, adds no edge; still negative after 5% |
| 2 | Confirm commission and model the Expert Fee (I54) | us/commission_check_us.py importing research.greyhound.commission_check | Betfair read calls, from Actions | Reconciliation, 0 trials; one rate within 0.1 pp on market net | S | Owner-run API reads |
| 3 | Guard rails: desk/risk and programme stop rule (I52, I55) | Stage and limits in horse-us-picks.json; RiskKernel.check in _send; us/programme_check.py | Settled P&L, ledgers | us-picks-programme-rule, n_rules=1, read every 30 days | S | Limits must be set before the dry run |
| 4 | Research harness (I32, I33, power helper from I43) | us/folds.py, us/block_batch.py, two placebos, lockbox_guard from the registration date | bsp_targets, ledger | Must reproduce 0.7235 / 0.5671 to 4 dp; the guard raises on any row after the lockbox start; batch void if a placebo passes | S | Monthly refits cost about 12x the Actions time |
| 5 | Exact HRN finish order (I1) | finish_pos from the page order; explicit pos_in_page on re-parse; us/finish_order_check.py | S3 HRN, DRF also_rans | us-hrn-order-check-1207: races >= 98%, positions >= 99%; misses reported by track and eased/DQ | S | No stored evidence yet; usable as lagged history only |
| 6 | Also-ran figures from the next card (I2, I17) | us/hrn_lastfig.py read-only re-parse; available_from = fetched_at of the k+1 card; missing_reason flag | S3 HRN bodies | us-hrn-backfig-1207: morning-vs-evening differences = 0 on all both-kinds days; match with placed figures >= 97% | S | Availability-date leak in rival, par and connection features |
| 7 | Canonical starter table (I3, I14, I9, I40, I31, I10) | us/runners.py + adapter; pre_off/post_off and available_from per column; declared field; canonical tracks | HRN, bsp_targets, DRF | us-starters-1207 reconciliation (join 0.8841 / 0.9994 within 0.005; duplicates 0); declared-field M2 within +0.005 | M | The pre-3-Dec declared field is an evening-flag proxy |
| 8 | CON-INT residual block (I19, I22, I18 flags) | us/blocks_connections.py, us/intent_us.py by import | Starter table | us-benter-conint-1208: Benter beside the decision price, Holm across the batch; n_eff floor per angle set before the read | M | 15-month trainer history; effect likely under 1 mnat |
| 9 | Line calibration and offset (I35, I34, I25) | us/line_cal.py, us/m2_offset.py; gamma nested inside each fit window | HRN line, BSP | us-line-cal-1207 and us-m2-offset-1207 on the lockbox, 2,500 races; share of races dropped for a blanked line reported | S/M | No money path; use as a nowcast input only |
| 10 | Race times and variant figure (I4, I16) | us/hrn_times.py, then us/speed_norm.py with every constant frozen | S3 HRN bodies, DRF times | us-hrn-times-1207: parse >= 95%, DRF time match >= 98%; then SPD as a Benter block in the batch | L | Figures are public; HRN may already adjust for variant |

### NEXT (needs stream days or backfill)

| # | Idea | Build | Data | Registered test | Effort | Main caveat |
|---|---|---|---|---|---|---|
| 11 | Maker markout census and capacity table (I47, I51) | us/maker_census_us.py (prefix wrapper); review_day.liquidity on every day; us/capacity_us.py | Stream from 4 Dec, S3 ledgers | Descriptive, 0 trials; scanned cells count as trials for any later rule, which is read only on unseen days | S | Late US flow is likely informed, so makers face adverse selection |
| 12 | BSP nowcast (I49, I39) | us/bsp_nowcast.py, ridge, expected-turn clock only | 30 clean stream days | us-bsp-nowcast: fit days 1-15, score 16-30, day bootstrap below the best of spn/spf/mid/LTP | M | spn/spf may already hold it all |
| 13 | Benter at the decision price, boosted (I37, I43) | us/benter_gbm.py, shallow trees, residual inputs only, no BSP-derived columns | Starter table + stream | us-benter-gbm: n from the power helper; placebo on the lockbox read too | M | Four linear fails; high overfit risk on about 20k races |

### LATER (paid or permissioned data)

| # | Idea | Build | Data | Registered test | Effort | Main caveat |
|---|---|---|---|---|---|---|
| 14 | Cramer PP running lines and PACE block (I5, I26) | us/cramer_lines.py, us/blocks_pace.py | Daily Cramer cards (subscription) | Parser parity with 18,646 lines; forward Benter at 1,500 races only after 60 card-days | M+L | Supply. Use each PDF only for its own card |
| 15 | Chart feed (Equibase or Brisnet) | Costing only, then a parser | Paid | None until the owner approves the spend | L | Spends money; owner decision |

## 7. Killed or parked

- MKT-R market-memory block (I15): killed. It is re-expressed public BSP, and M0 was null. ir_low_l1 may go into #13 if I12 shows the column is filled.
- Column audit (I12): runs only if an in-running column is used.
- Race-softmax objective for M0 (I36): killed. It calibrates a model with no edge.
- Outcome calibration layer (I38): parked until a block passes.
- Model pool (I41) and the M4 kitchen-sink forecaster (I42): killed. No money path, and too many researcher degrees of freedom.
- FRS freshness (I20), PST post bias (I21), FLD field strength (I24), PREF residuals (I28): killed or folded in as #13 inputs. All are public and thin.
- FL form lines (I30): parked. Heavy compute; fl_l3_ae may go into #13.
- FORM-NFP (I27): conditional on #5 passing.
- HAZ (I29): parked as a cheap single-column read if the batch has room.
- SIRE and pedigree (I23, I13): parked until the AW meaning and the match rate are verified; crop-lagged only.
- Horse identity resolver (I7): parked unless names carrying 2+ sires exceed about 1% of starters.
- Class ladder as its own block (I11, I18): merged into #8 as angles.
- Turn-clock study (I46): killed as a study. Only the hardening switch is kept (#1).
- Maker back on picks (I48) and the take-vs-SP router (I50): parked behind #11 and #12.
- Fractional Kelly (I53): parked until a Benter pass.
- HRN slug backfill (I6): add the Belmont At The Big A slug once approved; defer the rest.
- Earlier kills stand: lay at BSP (us-lay-bsp-1204), back-to-lay in running (us-b2l-stream-1203), the morning line as a Benter stage (us-ml-benter-1205), M1 MORNINGWAP (us-morningwap-check-1202), M0 beside the late book (us-latebook-1205).

## 8. First build batch: 4 pull requests, in order

Each PR runs as a GitHub Actions job with S3. None touches model/, trading/, auto_trade.py, betfair_recorder.py or live-*.yml.

1. **PR A - US execution safety.**
   - Changes: cap_ok in us/bettor.py on best back, spn and spf; LAPSE persistence; the defect fixes; tests in tests/test_us_bettor.py; us/sp_verify.py; us/commission_check_us.py.
   - Workflow: us-execution-check.yml runs the MOC verification against s3 bets_bsp for 4-5 Dec and the cleared-orders commission read. The commission read needs the owner's go-ahead for Betfair read calls.
   - Pre-registration: none (code and reconciliation, 0 trials). The pass rules above go in the PR body. The US_ORDER_MODE switch stays with the owner.
2. **PR B - Guard rails.**
   - Changes: horse-us-picks.json stage and limit slots (values left for the owner); RiskKernel in _send; a ledger read-back check; us/programme_check.py.
   - Pre-registration: append us-picks-programme-rule (n_rules=1, promote and stop conditions, trial count including CONTEST_RULE_VARIANTS) to reports/research_ledger.jsonl.
3. **PR C - Research harness.**
   - Changes: us/folds.py (monthly splits, purge, inner folds, lockbox_guard); us/block_batch.py with a noise placebo and a shuffled-date placebo; a power helper; a CI test that reproduces 0.7235 / 0.5671 and a test that the guard raises.
   - Pre-registration: us-harness-1208 recording the lockbox start date, the correction rule across both stages, and the batch void rule.
4. **PR D - Free data checks.**
   - Changes: us/finish_order_check.py and us/hrn_lastfig.py, both read-only over S3 HRN and DRF, writing to s3 sources/us/hrn/derived/.
   - Pre-registrations: us-hrn-order-check-1207 (races >= 98%, positions >= 99%) and us-hrn-backfig-1207 (morning-vs-evening differences = 0 on every both-kinds day; match >= 97%; available_from stored). Each is read once.

The starter table (#7) and CON-INT (#8) form the second batch, and they wait on PR D.

## 9. Decisions for the owner

1. Set US_ORDER_MODE=sp on us-stream.yml once PR A's check shows the 17 MOC fills matched at BSP.
2. Allow the Betfair read-only calls that confirm the US commission rate. Until then, every US P&L uses 5%, unconfirmed.
3. Set the desk limits: per-market worst case, daily loss stop and funds floor. Set them before the dry run.
4. Lockbox start: 8 Dec 2026, with 1-7 Dec treated as already seen. Or name another date.
5. Keep live picks at GBP2 tracking at BSP under the stop rule, or retire them to paper now.
6. Cramer: does the subscription allow an automated fetch? May the PDFs be copied to S3?
7. Approve the outward HRN fetches: the Belmont At The Big A slug (and other missing slugs) and, optionally, HRN horse pages for also-ran figures.
8. Whether to cost an Equibase or Brisnet chart feed. This is the only route to full-field margins, calls, weights and equipment.

## 10. Not yet used, noted by the critic

- DRF tables: claims (2,626 rows with new_trainer, the input for first-off-claim), scratches (12,272, for the declared field), track_condition (99.2% filled, the going proxy Jun-Sep), and per-day weather in raw_responses.
- HRN page fields: race footnotes (winner's trip), time.race-time (UTC), the horse-link URL. The '*' preliminary speed flag (us/hrn_parse.py:94-95) is a revision-leak risk for SPD.
- Field size: 13.81% of listed runners are unmarked and absent (us-hrn-census-1204); this moves NFP and FSS and belongs in #7.
- Betfair usaplace price files are not archived, which blocks any place-market feature.
- Cramer final_par can check home-built pars at 0 trials.
- No outward pull of Keeneland, OBS or Fasig sale prices exists; an owner decision.

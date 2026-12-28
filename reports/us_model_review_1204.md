# racing² - US Betfair model review (ashcroft us/), 4 Dec 2026

Result first: nothing in the US record is a tradable edge, and the one measured loss is execution, not selection. The BSP is about fair before commission and no forecast we hold adds to it. The plan is therefore: stop paying the spread, fix the tape and the gates, then run one cheap Benter test per candidate input. The only place a forecast could ever trade is against the late book (T-10 to T-2), which needs 30 clean stream days.

Every number below is quoted from the reader digest, with the path it cited. Nothing was re-run for this document, and I did not open the files myself.

---

## 1. Verdict on the current US model

- **What it is.** M0 is a LightGBM huber regression on the logit of race-normalised 1/BSP, refitted once a year. It has 58 features, and every horse feature is a lag of the same market's BSP (au/model.py:40-70, au/features.py:77-139). The "betting model" is separate: HRN Power Picks lines B and D, flat GBP5, with no price in the selection (us/power_picks.py:58-74, us/bettor.py:45).
- **It learns form but adds nothing to the BSP.** MAE of log chance is 0.7235 against 0.8564 for last-run and 0.9510 for uniform. The blend with BSP is -0.09 mnats a race (90% -0.149 to -0.037) on 168,028 races (reports/research_ledger.jsonl line 1323). AU has the same shape at 0.725; the UK model with form reaches 0.398-0.403 (au/README.md). The gap is data, not technique.
- **The live loss is execution.** Best back / BSP is a median 0.92 at T-2. The 91 settled picks made +1.5% at BSP and -14.6% at prices taken (brief fact 5; one day, and 58 of 117 bets that day went on in a 20-second burst at 14:46 UTC, per us/review/bets_2026-12-03.csv). Lines B and D were chosen on capped win-plus-place contest points over 150 rule variants on 248 races, not on exchange value (winchell contests/scripts/pick_rule_dataset.py, eval_pick_rules.py).
- **What is wrong structurally.**
  - No US form, class, surface or connections in the model.
  - History is censored to Betfair-listed tracks: 524 of 1,240 picks were at unlisted meetings (ledger line 1317).
  - M2 trains on evening pages and would be served on morning pages.
  - Commission is 2% in some scripts and 5% in others.
  - The registered deflated-Sharpe gate is not coded anywhere in us/.
  - The stream recorder drops a market 15 minutes after its scheduled off.
- **What is right and should be kept.** Row accounting, the FORBIDDEN name guard, the cut-and-rebuild leak check, the blend fitted on earlier out-of-sample years, the whole-race bootstrap, pre-registration, the M1 void recorded rather than dropped, idempotent order refs and the S3 kill switch (us/data.py:113-141, au/features.py:20,147-168, us/bettor.py:69-72,174-189). The stream already records what an execution model needs: full ladder, traded by price, SP near/far and SP money at conflate 0 (us/stream_record.py:46,65-82).

---

## 2. Bugs and leakage risks to fix first

**Money and gates**

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | us/bettor.py:262-270, 143-146 | Sends a taker LIMIT at the best back at scheduled T-2 with no reference price. | Default to an SP order (LIMIT_ON_CLOSE). Live change - needs owner sign-off. Check Betfair SP minimum sizes for a GBP5 back first (not verified in the repo). |
| 2 | us/bettor.py:264-273, 149-151 | The 30-1 cap does not bind on the BSP leg or on the empty-book path. | LIMIT_ON_CLOSE at 31.0 enforces it. Add a test for the empty-book path. |
| 3 | us/bettor.py:191-199, 174-177 | SKIPPED and FAILURE decisions are forgotten after a restart; paper mode re-logs every bet. | Restore a "decided" set from the ledger on load; dedupe paper lines. |
| 4 | us/bettor.py:369-371, 387-396 | Catalogue, post times and picks are read once at start. Late-listed markets are never bet, and the loop can exit before the last race (392-395). | Re-read the catalogue every 300 s, re-run match_picks, exit only when every market is in play, closed or decided. |
| 5 | us/power_picks_parse.py:13, 46, 70-74; us/power_picks.py:65-70 | A non-fractional morning line drops the row and shifts HRN ranks silently. title_date is never checked. | Accept "Even"/blank, assert ranks 1-4 present and title_date equals the file date, add a PDF fixture test. This also contaminates every HRN rank study, so date-stamp the fix. |
| 6 | us/power_picks.py:91-97, 106-111, 133-134 | The 12:07 UTC re-download can erase a track's picks on a transient fetch failure. | Never overwrite a track with an empty fetch; report "not posted" and "fetch failed" separately. |
| 7 | us/model.py:45, us/backtest_picks.py:40, us/morning_check.py:32, us/review_day.py:46,289, au/model.py:39 vs us/lay_study.py:36 | Commission is 2% in some places and 5% in others, charged per bet although two horses were backed in 45 of 72 races on 3 Dec. | One COMMISSION_US in us/config.py (default 5% until the owner confirms the account rate), market-net helper, wrap au.model.score rather than edit au/. |
| 8 | us/*.py (grep for overfit/deflated returns nothing); us/lay_study.py:91-103 | The registered DSR >= 0.95 gate is not implemented. | us/gate.py wrapping research/overfit.py with a US TrialLedger. Count the 150 contest variants behind B and D. |

**Tape**

| # | Where | Problem | Fix |
|---|---|---|---|
| 9 | research/horse_stream_record.py:41,45-50 via us/stream_record.py:130-131 | Market dropped 15 min after scheduled off; no clk resume; MAX_MARKETS 190. | Override the pick function in us/ only: keep until CLOSED or 45 min after scheduled off. Store clk/initialClk. |
| 10 | .github/workflows/us-stream.yml:73, 79-84 | `wait $STREAM \|\| true` swallows the recorder's exit; a dead night stays green. No test gate. | Fail the step on early exit or a stale status file; add a test step. |
| 11 | us/review_day.py:82-88, 68-75 | All pending checkpoints are filled from one late message; no snapshot time stored. | Store the timestamp; null a checkpoint first seen late. |
| 12 | us/review_day.py:89-92, 101-108 | The in-running window may count BSP reconciliation volume (plausible, not verified). | Start the window one message after the turn. |

**Model and M2 (before the one-shot read us-bsp-m2-hrn-1202)**

| # | Where | Problem | Fix |
|---|---|---|---|
| 13 | us/hrn_join.py:41-67; us/hrn_feed.py:107-141 | M2 features use the evening page: final scratches, a normalised line over survivors and race_scratched. The backfill is evening-only, so no historical morning state exists. | Use the printed ml_text, normalised over all listed runners including scratched and also-eligible. First prove morning = evening for ml_text on days holding both kinds. |
| 14 | us/hrn_join.py:48 | Also-eligibles that drew in are dropped (18 of 627 evening rows carry the flag on the one day held locally). | Keep AE rows that have a BSP. |
| 15 | us/hrn_feed.py:113-114, 131-137 | Any non-200 or zero-entry page is stored as 404 and never retried. | Store the real status and retry. Old 404 rows have empty bodies and need a refetch. |
| 16 | us/hrn_join.py:22-32, 75-78, 87 | 32 slugs against 84 Betfair tracks, last-match-wins substring logic. "covered" is by date, not track-day. | Explicit Betfair-venue to slug table, frozen before the read; list unmatched tracks. |
| 17 | .github/workflows/us-model.yml:10, 21 | The Monday cron rescans hrn_years 2025-2026 before the registered read. | Remove hrn_years from the cron. Record in the ledger whether a Monday run has already scored them. |
| 18 | au/features.py:70-82, 155; us/model.py:138-144 | Same-day name clashes let shift(1) read today's BSP and result. The US run never reports the count, and leak_check cannot see it (its cut keeps the whole day). | Report the clash count over the full table; US leak check that cuts before the day's first off. |
| 19 | us/model.py:127; au/features.py:37, 127-132 | Final-field look-ahead in field and all within-race features. | Declared-field variant on HRN-covered rows (price files do not list earlier removals). Low betting cost at T-2 or BSP; matters for a morning forecast. |
| 20 | us/data.py:124 | Duplicate (market, selection) rows keep the first file blindly. | Prefer the row with a BSP and a result; log the count. |
| 21 | au/features.py:124-126 | Track and family are alphabetical integer codes built on the whole table and not persisted. This blocks any live scorer. | Persist the category list in us/ (categorical or fold-fitted encoding). |
| 22 | us/hrn_feed.py:84; us/bettor.py:318, 323 | Fixed UTC-5 date; bettor day key is UTC while the recorder uses uk_today(). | zoneinfo America/New_York; one explicit racing-day key. |

**Housekeeping**

- us/README.md and desk/strategies/horse_racing/horse-us-picks.json are stale ("stage 1 not yet run", a PLACE leg that cannot exist).
- Preregistrations us-b2l-stream-1203 and us-lay-bsp-1204 have no result line in the ledger (lines 1347-1348).
- A plain-text login is committed in /home/user/daily-horse-scraper/liveentries_declarations_scrapping.py lines 22-24. Rotate it and move it to environment variables.
- winchell us_form_model_v2.py softmaxes a binary LightGBM with a fixed 0.5/0.5 ensemble weight. Keep its seeded row shuffle: DRF lists starters in finishing order, a leak found 17 Nov 2026.
- DRF traps: filter distance_unit='F', not breed (2,085 "Thoroughbred" races are over yards); distance_value is truncated; off_time_millis is not an off time (usracingresultsdb drfresults/schema.sql, parse.py:153-158).

---

## 3. Data we hold and data to source

| Asset | Where | Coverage (source of count) | What it unlocks | Cost / access |
|---|---|---|---|---|
| US BSP targets | S3 sources/us/bsp_targets.parquet | 2012-2026, 2.33m runners (fact 4; ledger 1323). Winner only, no surface or connections. | Target, market-memory features, lay/back cells, pp_vol weights | Held; Actions only |
| M0 out-of-sample prices | S3 sources/us/model_report_oos.parquet | Test years 2018-2026 (us/model.py:179-184) | Scorecard by band without a refit | Held; lacks race_family, h_n, pp_vol columns |
| US Exchange Stream | S3 betfair_stream/us/<day>/ | From 3 Dec 2026, one day read | Only pre-off price path: replay, nowcast, closing model | Held; biased until the recorder fix |
| Bet ledger, settle files | S3 sources/us/bets/<day>.jsonl | From 2 Dec; depth from 4 Dec | CLV per bet, slippage | Held; no order lifecycle yet |
| HRN feed (S3 copy) | S3 sources/us/hrn/morning_lines.sqlite | Daily morning and evening pages; evening backfill toward 2015 for 32 slugs. Depth: no data found from here. | Morning line, post, sire, trainer, jockey, finish order, HRN speed, payoffs; headers carry distance, surface, class and purse | Held; coverage unmeasured |
| HRN snapshot (local) | winchell_ea_ratings/contests/data/morning_lines.sqlite | 2,408 entries 18-19 Nov, 536 results 18 Nov | Test fixtures only | On disk |
| Runner feature store | winchell contests/data/features/runner_features.csv | 11,608 rows, 1,316 races, 18-30 Nov; 6,897 starters in 923 result races | Full-field morning-line model; left side of a BSP join | On disk |
| Power Picks (all 4 ranks) | winchell contests/data/parsed/power_picks.csv; S3 sources/us/power_picks/parsed/ | 1,368 rows, 342 races, 15 days, 13 tracks; all tracks from 3 Dec | HRN rank, score (low = best), lead as Benter candidates | Held, growing |
| Cramer PPs | winchell contests/data/parsed/hrn_cramer.csv | 1,071 runners, 125 races, 1-3 Dec; no results joined | Whole-field PSR, DSLR, pars | Forward only; relies on manual PDF upload (no automated fetch found) |
| DRF form predictions | winchell contests/model/runner_preds_v2.csv | 51,591 runners, 7,149 races, 53 tracks, 15 Jul - 14 Sep 2026 | First Benter test against BSP | On disk; needs a DRF-code to Betfair-venue table and a copy to S3 |
| DRF results | usracingresultsdb/data/drf_results.sqlite | 10,988 races, 63 tracks, 14 Jun - 14 Sep 2026; connections for first three only; winner payoff only | Class, purse, surface, fractions, scratches (12,272), claims (2,626), winner tote price | On disk. Ingest stopped 15 Sep and the endpoint serves about 30 days - restart is an outward call needing owner go-ahead |
| Betfair Historic BASIC | S3 sources/betfair_historic/bundles/horse_racing_basic_2024.tar | Jan 2024 - early Oct 2026; US market count: no data found; bundle noted as cut short | Possible free US early-price history | Held; last-traded only, no size |
| Worldwide runner file | HorseRacesBackend/breeding/data/horses-2014..2024.csv.gz | 160,552 USA-foaled horses, 4,713 sires | Sire priors | On disk, but an undated career snapshot - leaks if used on past races |
| US sale records | winchell-analytics/public/data/sales/historic-sales-analysis/sales-records.json | 10,960 lots 2024-25; 1,081 breeze ratings | One proprietary debut test | On disk; no price column |
| Speed-figure pipeline | racing-speed-figures/src/speed_figures.py | UK/IRE: r 0.925, MAE 6.7 lb on 600,708 runners | Method and UK testbed | On disk; no US figures exist |
| **To source:** full-field charts, final tote odds, PPs | Thoroughbred Data Hub (innovationhub@jockeyclub.com); Equibase 2023 dataset | Pricing not published; availability unverified | Runner-level figures, tote as a second public | Owner enquiry. Equibase terms bar scraping |
| **To source:** live tote odds by cycle | No priced source found | no data found | Late tote vs exchange gap | Unknown; do not buy before a free sample |
| **To source:** paid PPs | DRF Classic $4.95, Formulator $5.50 a card; TimeformUS $3 a card (undated, unverified) | - | Speed and pace history | Owner approval |

Unreconciled between readers, to settle in the data census:
- DRF surface counts differ: Dirt 8,627, 8,700 and 9,091 are all quoted.
- The picks file has 1,471 rows to 2 Dec; the ledger backtest used 1,240 picks to 30 Nov.
- Track maps differ: 32 slugs in us/hrn_join.py, 23 codes in us/bettor.py, 10 in us/backtest_picks.py.

---

## 4. Ranked roadmap - top 12 after merging duplicates

Merged ids are in brackets. US trials already registered: 7 + 16 + 1 + 6 + the lay-study cells (ledger lines 1316-1348). Each new arm raises the bar, so arms are kept few.

### NOW - this week, data in hand

**1. Bet the picks at BSP with a 31.0 limit; paper-log the T-2 best back [I16 step 1, I37 step 1, I15 order part]**
- Build: us/bettor.py uses LIMIT_ON_CLOSE (minimum price semantics, 31.0) in place of early_instruction; the paper arm logs best back at T-2 for the same picks.
- Data: none new.
- Test: pre-register a forward paired read, same picks, BSP vs T-2 take, 30 forward days, read once, excluding 3 Dec. Metric: mean log(price / BSP) and settled P&L on market net at the account rate.
- Why the market is wrong: it is not. This stops us being the wrong side; the taker pays a median 8% under BSP at T-2.
- Effort: S.
- Caveat: expected result is about minus commission, not profit. Live change needs owner sign-off. SP minimum sizes for a GBP5 back are unverified. Do not quote the one-day 16-point gap as the saving.

**2. Harden the recorder, record our order lifecycle, start the nightly panel [I30, I44, I43]**
- Build: us/stream_record.py own pick function (keep until CLOSED or 45 min), clk resume, failing workflow step. us/bettor.py polls orders() (trading/exchange.py, import only) each pass. us/stream_panel.py with snapshot timestamps, spn/spf and SP money. us-review.yml nightly from the S3 ledger.
- Test: pass/fail, no trials. At least 99% of subscribed markets with CLOSED, BSP and winner; every live bet has a lifecycle row reconciling to cleared orders; idempotent rerun; compare 5 nights before and after.
- Why: enabler. The late-off races now lost are the ones with the most pre-off drift.
- Effort: S for the recorder, M with the panel.
- Caveat: mark a clean-tape start date in the ledger; registered reads use days from then only. The nightly job prints counts only for unread registrations (no peeking). 45-minute holds push toward the subscription limit.

**3. One commission constant, market-net settlement, the DSR gate [I31, I34 part]**
- Build: us/config.py COMMISSION_US, us/settle.py, us/gate.py (research/overfit.dsr_check, deflate_table, TrialLedger). Append the two missing result lines. Fix us/README.md and the desk JSON.
- Test: unit tests on a two-runner market; the gate fails a synthetic 30-day series at the current trial count; CI grep for literal 0.98/0.95.
- Why: with BSP about fair, the commission rate is the whole expected return.
- Effort: S-M.
- Caveat: corrected re-reads cannot promote any cell. The rate must come from the owner's statement; default 5% until then. The Expert Fee applies to any US profit (ledger line 649).

**4. Harden the bettor and the picks parser [I38, I18 part 1]**
- Build: two PRs. (a) parser asserts, no overwrite on empty fetch, persisted SKIPPED/FAILURE, write all four ranks and alternates, test gate on us-stream.yml. (b) catalogue refresh, loop exit, day key, funds check, failure breaker, one position a race, one shared match_picks.
- Test: named cases in tests/test_us_bettor.py and tests/test_us_power_picks.py. Ten nights of "picks matched / picks at listed meetings", with "Betfair does not list" and "we did not map" split.
- Effort: M.
- Caveat: no edge. A paper night between the two PRs. HRN rank panels start only after the parser fix date.

**5. Benter second-stage harness, first read on the DRF form predictions [I1, I40]**
- Build: us/benter.py (generalise au/model._fit_blend lines 90-104 to K columns, _race_boot for intervals); a DRF-code to Betfair-venue table; us-benter.yml. Whitelist p_model and bsp only into the logit - the file also carries pos, won and win_pay.
- Data: runner_preds_v2.csv copied to S3 as a new file; bsp_targets.
- Test: pre-register "us-benter-drf-v2", 1 trial. Report join rate by track first and state a minimum scored-race count (critics suggest 2,500) or declare the read underpowered. Fit fold 1 (15 Jul - 14 Aug), score fold 2 (15 Aug - 14 Sep). Metric: delta winners' log loss per race vs beta x log p_bsp alone, 90% race bootstrap. Pass: interval excludes zero and alpha > 0. Report beta alone first (should be near 1).
- Why the market might be wrong: a results-and-class model is the first input not made of lagged BSPs. Prior is a null: form model log loss 1.8315-1.8713 (model_eval_v2.json) against BSP 1.6019 on winners (ledger 1323), on different samples.
- Effort: S-M.
- Caveat: a fail closes "this model", not form models in general (3-month memory). Every later candidate goes through this one module; several families need a Holm correction or counted trials.

**6. Fix M2 inputs and the leak check, then read M2 once [I2, I32, I33]**
- Build: items 13-20 of section 2 in us/ only; us/leakcheck.py (scramble-a-day on the full M2 list, clash count on the full table); tests with a page fixture.
- First step: count S3 evening pages where scratched runners keep ml_text, by year. If old layouts drop them, say so in the registration.
- Test: all tests green; join report by track-day; leak check moves nothing; then the registered read (error below M0 and below the morning line alone on HRN rows, 2025 and 2026).
- Why: the morning line is the strongest single input we know - log loss 1.78124 alone on 923 races against 1.78116 for the full feed model (winchell contests/model/feed_model_preds.csv).
- Effort: M.
- Caveat: M2 forecasts the BSP and has no price to trade against until item 10. Do only the defects that change the read; freeze the track map before it.

**7. Scorecard and data census [I14, I34, plus the first steps of I5/I45, I7, I28, I46]**
- Build: us/score.py on the stored OOS file - MAE weighted by p_norm (primary) and pp_vol, the lay study's 9 BSP bands, field size, track, year, KL, reliability, public R2 by track, BSP winners' log loss by pp_vol tercile; baselines mean-3 chance and ridge. us/model.py writes race_family, field, h_n, h_days and pp_vol into the OOS parquet on its next run. Census job: HRN pages by slug x month with results and speed share; count of US WIN markets in the BASIC bundle; HRN header parser (distance, surface, class, purse - confirmed present on the local fixture page) into a new races table.
- Test: descriptive, zero trials. Must reproduce pooled 0.7235 and the 168,028-race blend sample. Fix bands and the primary metric in the ledger before running.
- Effort: S-M.
- Caveat: segment tables are not hypothesis-generating without a new hold-out. 2018-2026 has been seen.

Also NOW, with no build: ask the owner four questions (see the end).

### NEXT - needs 20+ clean stream days or a backfill

**8. Execution replay: take vs passive limit with BSP fallback vs BSP only [I16 step 2, I37 step 2]**
- Build: us/exec_replay.py on research/greyhound/stream_replay.py (SimOrder, replay, close_pnl), strict queue.
- Test: pre-register 3 arms before reading any day after the clean-tape date. First 20 clean days; sample selected on a pre-off price (best back or LTP at placement under 31.0), not on BSP. Metric: mean log(price / BSP), 90% race bootstrap, and P&L on market net. Pass for the passive arm: paired difference vs BSP-only above zero and DSR >= 0.95 on the daily difference with all US trials. Report fill-conditional CLV.
- Why the market might be wrong: takers in a late-forming book pay the makers' margin (UK takers near the off lose 0.65-2.0% to BSP, small-book-late-1111). A resting order with SP fallback may collect some of it.
- Effort: M.
- Caveat: adverse selection (fills on drifters). SimOrder must be validated against our own real limit fills from item 2 first. A GBP5 order is a real share of a book with a median GBP300 traded a runner (reports/other_markets_and_stakes_1002.md).

**9. HRN Power Picks and Cramer PSR as Benter candidates, one fixed read [I26, I39, I13, I47 archive part]**
- Build: us/panel.py - one row a runner with rank dummies, score z, lead, in-top-4, psr_z, psr_rank, BSP, result. Files stamped fetched_at_utc; use only files stamped before first post. Archive Cramer daily.
- Test: pre-register now, 2 trials (HRN block; PSR block), block-level likelihood-ratio through us/benter.py. Read once at a fixed joined-race count (2,000 for HRN; 3,000 for PSR). No interim looks at outcomes. Until then B and D stay at tracking stakes at BSP; a fail retires them.
- Why the market might be wrong: probably it is not. Benter's tipster consensus added 0.0002 to the public fit against 0.0090 for a fundamental model (gwern.net/doc/statistics/decision/1994-benter.pdf). The tote crowd already bets rank 1 down - median 1.4-1 against a 2.5-1 morning line on 39 starts (pick_rule_dataset.csv). PSR covers the whole field and is untested.
- Effort: M.
- Caveat: Cramer depends on a manual PDF upload. Drop the rank-3 lay as a separate rule - rank 3 won 12.7% against 16.9% for rank 4 on about 200 starts each (pick_rule_dataset.csv), which is noise.

**10. Stream panel, BSP nowcast, closing model stage 1 [I17, I41, I11, I20]**
- Build: extend the item-2 panel. us/bsp_nowcast.py (ridge, at most 6 features). us/score_day.py, a live M0 scorer with frozen categories. us/closing.py importing model/race_book.closing_inputs and fit_closing_model unchanged.
- Day-one number: share of runners with a non-null spn/spf at each checkpoint on 3 Dec. If low, the nowcast is ladder-only.
- Test: one registration, read once at 30 clean days, walk-forward by day, checkpoints anchored to the scheduled off (turn-anchored shown as descriptive only - the turn is not knowable live).
  - (a) Nowcast: MAE of log price vs BSP at T-2 against the best of spn, spf and their mean. Pass: paired interval excludes zero.
  - (b) Closing model: 2 columns (normalised morning line, M0 trained before the first stream day) x 2 checkpoints (T-10, T-2). Market column = best back with size >= stake and age <= 60 s, else drop the row and report the share dropped. Primary = M0 at T-10. Pass: model beta 90% day-block interval above zero and gain above a placebo column.
  - A pass licenses a separate single-arm trade registration, preferably a maker arm.
- Why the market might be wrong: this is the only US analogue of the UK edge. The UK model has weight 0.00-0.01 beside BSP but 0.263 beside an earlier price (reports/race_book_model.md:20-45). US best back / BSP is 0.87 at T-10.
- Effort: L.
- Caveat: AU gate A found model-ordered drift (+6.2% vs -4.0% CLV by fifth) smaller than the spread paid, and the AU early lay died on stale prices (au/README.md). Capacity on these books is pounds a day.

**11. Real US form history from the HRN archive: identity fixes, speed windows, class and surface [I5, I45, I6, I7]**
- Gate: the item-7 coverage table. Register only when 24+ months are held for a fixed track set.
- Cheap pre-check now: a Benter read of last_speed z beside BSP on forward rows held. Build the history only if the term is not flat zero.
- Build: us/form_history.py (one row a starter from HRN results), us/form_features.py (au/features._prior_window, model/form_windows._Days, model/lagsafe day-lagged helpers for trainer and jockey, model/shrinkage), class and surface from the header parser.
- Test: pre-register "us-m4-hrn-form", 2 arms, paired MAE of log chance vs M2 on HRN-covered rows, placebo and scramble-a-day. Benter hold-out months fixed before the MAE read.
- Why the market might be wrong: M0's debut flag and days-since-run are wrong wherever Betfair did not list the last run. UK error sits at 0.50-0.57 in maidens against 0.34-0.37 in handicaps (reports/model_review_1120.md:100-110).
- Effort: L.
- Caveat: fatal as scored - depth unknown, 32 slugs, evening-only, HRN speed on 284 of 536 local result rows. HRN speed is public and already in tote money; the UK found trainer and jockey A-E barely carries forward (Spearman 0.09, 0.16). Expect a forecast gain, not an edge.

### LATER - needs paid or licensed data

**12. The tote as a second public, and full-field charts [I12, I23, I8 step 2]**
- Free first: (a) a winner-only log(tote / BSP) table as a rider on the item-5 join, sizing only, zero inference (selected on the outcome). (b) the UK testbed - add shifted speed-figure features to a Betfair-only baseline on the Timeform archive (racing-speed-figures/data/raw); pass = paired MAE interval excludes zero. This is the go/no-go on ever buying US charts.
- Then: owner enquiry to the Thoroughbred Data Hub. If full-field final odds are obtained, 1 trial: win ~ log p_bsp + log p_tote on one year, fit first half, score second.
- Why the market might be wrong: the US pools are deep and the exchange is thin; no public study exists (no data found). About 40% of pool money arrives in the last minute (Gramm and McKinney 2009, ECU1202.pdf).
- Effort: M after sourcing.
- Caveat: the informed tote is the final tote, known after the gates open. The T-2 board is the uninformed part. Spend nothing on a feed until a free live-cycle sample shows the T-2 board adds to BSP.

---

## 5. Ideas killed or parked, and why

- **I29 in-running lay-the-field / front-runner** - three fatal verdicts: no in-running US liquidity, every UK in-play cell negative. Keep one census column in the panel.
- **I15 / I42 Kelly staking** - nothing to size; no candidate has passed a Benter gate. Keep one-position-a-race (item 4) and a capacity table from the panel.
- **I19 maker quotes around the nowcast** - needs a nowcast that does not exist, and the lead arm fills only on drifters. Reconsider as a lay-side maker arm after items 8 and 10.
- **I8 US speed figures from DRF** - winners only, 93 days, zero overlap with the stream. Only the UK testbed survives (item 12).
- **I9 sire priors from the worldwide file** - undated career snapshot; the crops rule still leaks. The breeze-rating trial waits until matched debutants are counted.
- **I6 connections as its own trial** - same data blocker as I5, low prior. Folded into item 11.
- **I25 liquidity cells** - pp_vol is not known at bet time; 18 more trials on a hold-out already read. Descriptive exponent only (item 7).
- **I24 NYRA rule trials** - back-all and lay-all are known losers at 5%; confounded dates. Descriptive split only.
- **I21 signed order flow** - UK steam adds nothing beyond BSP (-2.41 mnats). Two pre-named columns in the nowcast at most.
- **I22 scratch event study** - Betfair's handling of unmatched bets at removal is unverified and probably removes the stale offers. Log removals in the panel.
- **I27 HRN steam trade arm** - a conditional subset of a rule that already lost (fact 5). Keep as a descriptive by-rank table.
- **I10 Plackett-Luce form model** - polishes a model 0.05-0.09 log loss behind the morning line. Only if item 5 shows alpha above zero.
- **I3 / I35 softmax objective and ensemble; I4 / I36 M3 price-only blocks** - parked, not killed. Still market memory with zero weight beside BSP. Run only if item 10 shows a model term carries weight. Note market_rating.py's FIT_UNTIL of 2021-01-01 sits inside the test years.
- **I28 BASIC bundle beyond the count** - last-traded prices with no size, the case the AU staleness check killed. Never register a rule from it alone.
- **I46 DRF model read** - 93 days, results file, top-three connections. Restart the ingest only.
- **I47 300-race PSR rule and feature cache** - cannot resolve an edge at 300 races; the cache invites nightly sequential testing.
- **I18 turn hazard model** - its gain disappears once bets go at BSP.
- **HRN rank-3 lay as a rule** - best of 16 descriptive cells on 12 days (ledger 1317).
- **I12 / I23 paid tote feed now** - no source or price found.

---

## 6. The modelling plan

**Targets**
1. Pre-market BSP forecast: the within-race distribution p_norm (existing target). Judged on error against BSP first.
2. Late BSP nowcast: log(BSP) from the book at scheduled T-10 and T-2.
3. Win given the public: conditional logit of the winner on log p_bsp plus one candidate block. This is the only target that defines an edge.

**Model families, and why each**
- Linear conditional logit (us/benter.py) - the Benter second stage and the plain baseline. Few parameters, right for forward panels of 2,000-3,000 races.
- LightGBM per-runner huber (current M0) - kept as the frozen baseline.
- LightGBM race-level cross-entropy and the UK three-member ensemble (model/bfsp_model.py, import only) - trains on the scored quantity. Parked until a forecast has trading use; when run: 4 arms, tune on 2018-2024, read 2025-2026 once.
- Ridge / GLM on the same features - shows how much the trees add; primary family for the nowcast, where days are few.
- Closing-price conditional logit (model/race_book.py, import only) - the model-beside-the-late-book test.

**Validation**
- Expanding walk-forward by year for history; by day for stream panels.
- Tuning on inner folds only, with the last 12 months locked and read once.
- Forward panels: fixed read date or race count registered before the first row.
- Leak controls on every block: scramble-a-day, clash count, cut before the day's first off, shuffled-label control, placebo block and seed repeat as the noise bar (UK placebo +0.0022, seed floor 0.0016, docs/FAST_LOOP.md).
- Stream reads use clean-tape days only and scheduled-off anchoring.

**Metrics**
- Primary: p_norm-weighted MAE of log chance vs BSP; pooled unweighted kept for continuity with 0.7235.
- By the lay study's 9 BSP bands, field size and track.
- KL(p_norm || p_model), winners' log loss, 10-bin reliability, Brier and concordance guards.
- For execution: mean log(price obtained / BSP) and settled P&L on market net at the account rate.

**The Benter model-plus-market test**
- One module. Stage A: beta x log p_bsp alone (expect beta near 1). Stage B: add one block.
- Pass: delta log loss per race has a 90% race-bootstrap interval excluding zero in favour, and the block coefficient is positive, on held-out dates.
- Holm correction across families, or every family counted as a trial for any follow-on rule.
- Candidate order: DRF form p (now), HRN block and PSR block (fixed race counts), HRN last_speed z (pre-check), M2 (reported, expected null), tote (if sourced).

**Go-live gate**
1. The candidate passes the Benter test, or the closing-model beta passes at T-10.
2. One rule with one pre-stated threshold is registered; paper for 30+ forward days (research/overfit MIN_OBS), read once.
3. Deflated Sharpe >= 0.95 on daily settled P&L counting every registered US trial; CLV at the settled price not below zero; positive in both halves.
4. Capacity stated in GBP matched a day.
5. Owner sign-off for any live switch or stake change. Until then: tracking stakes, SP orders.

---

## 7. First three build steps, in order

**PR 1 - recorder keeps the tape (us/ and us-stream.yml only)**
- us/stream_record.py: own pick function - keep a market until its definition is CLOSED or 45 minutes after the scheduled off; store clk/initialClk and resume.
- us-stream.yml: add a test step; fail the job if the recorder exits early or the status file is stale.
- Nightly completeness line to S3: share of subscribed markets with CLOSED, BSP and winner; reconnect gaps.
- tests/test_us_stream_record.py: late-off case, resume case.
- Ledger: one line marking the clean-tape start date.
- Done when: tests green and one night shows the completeness number. Target at least 99%.
- First because every lost night delays the 20 and 30 day reads.

**PR 2 - SP order and paper comparison in the bettor (flagged, default unchanged until sign-off)**
- us/config.py: COMMISSION_US (5% default, flagged "to be confirmed") and ORDER_MODE.
- us/bettor.py: LIMIT_ON_CLOSE instruction at 31.0 behind ORDER_MODE; log best back at T-2 beside every pick; persist SKIPPED/FAILURE on load; poll orders() and append matched size, average price and time.
- us/power_picks_parse.py: rank and title-date asserts; no overwrite on an empty fetch.
- tests/test_us_bettor.py and tests/test_us_power_picks.py: empty-book path against 30-1, restart after SKIPPED, "Even" morning line, missing rank.
- Ledger: pre-registration of the paired BSP vs T-2 read, 30 forward days.
- Done when: tests green and one paper night writes both prices for every pick. The live flip waits for the owner's yes and the SP minimum-size check.

**PR 3 - Benter harness and the first read**
- us/benter.py: K-column conditional logit, race bootstrap, column whitelist.
- us/track_map.csv: DRF code and HRN slug to Betfair venue, built from the stream catalogue.
- .github/workflows/us-benter.yml: copy runner_preds_v2.csv to S3 as a new file; join to bsp_targets; write join rate by track, rows dropped by reason, beta alone, alpha, delta log loss with interval.
- tests/test_us_benter.py: recovers known weights on synthetic races; a shuffled column gives alpha near zero.
- Ledger: "us-benter-drf-v2" registered with the minimum scored-race count before the run reads fold 2.
- Done when: the workflow run posts the join table and the single registered result line.

Next in line: PR 4 is us/settle.py and us/gate.py (item 3); PR 5 is the M2 fixes (item 6).

---

## Decisions for the owner

1. **Account commission rate on US markets** - from the statement. It re-signs every US result.
2. **Sign-off to switch live bets to SP orders** (item 1). The alternative is to keep paying a median 8% under BSP at T-2.
3. **Go-ahead to restart the DRF ingest.** The endpoint serves about 30 days and the archive stops at 14 Sep 2026; each day not ingested is lost.
4. **Can the Cramer PDF be fetched automatically** under the current subscription, and do you want the Data Hub enquiry sent?

Not verified in this review:
- S3 contents: targets, the M2 report, HRN backfill depth, the BASIC bundle.
- The account commission rate.
- Betfair SP minimum sizes.
- Betfair's handling of unmatched bets at a US removal.
- Whether a Monday run has already scored M2 on 2025-2026.

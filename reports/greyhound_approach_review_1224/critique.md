# Completeness and synthesis (24 Dec 2026)

## Lead points
- Fix `PRICE_YEARS` before 1 January 2027.
- Before building features, settle two questions: is the pit gain point-in-time (test 1), and why did the live residual fail in Aug-Oct 2026 (test 2)?
- The pit arm kept its lead through the bad months. Over Aug-Sep 2026 (7,643 races) current was -0.00071 a race against the BSP and pit +0.00116. The difference is +0.00187 (90% +0.00075 to +0.00299). My post-hoc calculation from run 50047390916, script `crit_calc.py`. So a sharper market does not explain all of the hole (inference).

## 1. Coverage
**Engine.** On the test frame it gives 408 card-safe features, 406 after the two barred BSP columns. The three reviews cover 158 (core) + 188 (parity, hrb, intent) + 60 (lib, etime, ability) = 406. About half are named only by family (`gp_lead_{7}`); I found none uncovered.

**Pit.** `TABLES` lists 62 tables, and all 62 are named in a review. Thin spots, which I read myself:

| File | Finding |
|---|---|
| `pit/ids.py` | A key table, not a feature. Correction: `pit/__main__.py` passes `last.year` for ids and the price tables, so only the default argument stops at 2026. The nightly build will read 2027 prices; the engine will not. |
| `pit/__main__.py` | `--last <past day>` writes to the served prefix. Use a separate store. |
| `irish`, `seq` | Read, never run in the leak check. Test 1 covers them. |
| `blocks/fcast.py`, `forecast_price.py` | Not live. The join does not use `canonical_track`, so Star Pelaw, Valley, Central Park and Suffolk Downs would miss if Betfair uses the old names (inference). |
| `nn.py`, `stack_model.py` | No reviewer covered these. (a) Each network stops on wall-clock time (1,800 s over 3 seeds), so a slower runner can give a different model. (b) One early-stopping slice sets the rounds, the stack weights and the stretch, so all three can overfit it. No live money. |

**Still not covered (S3 only):** real fill rates, blank-comment share, pit-arm importances, results by grade and distance.

## 2. Contradictions, and my reading
1. **Pit arm "failed on place".** The fail came from undiscounted Harville. With a discount, pit less current is about +0.0023. The registered fail stands; the reason for it does not.
2. **"The forward reading contradicts it."** No. That compared a loss per runner with a gain per race, for 6 tables rather than 37.
3. **The fade: leak or decay?** Execution suggests look-ahead. But 2025H2 and 2026H1 stayed strong. Unresolved; test 2.
4. **Is the place lay sound?** The residual's slope is 1.108 on the place SP to May 2026, but only 0.21 for second place given the win BSP. The place SP is the opponent, so judge place models on it.
5. **Pick by price, or by edge?** `prediction_shape-03` favours short prices. On risk-adjusted profit the net-edge rule (`execution_benter-2`) wins.
6. **Prune the pit set first, or confirm first?** Confirm. The 24 served tables already leave out most of the failed ones.
7. **Size step to GBP100.** The review's +0.035 bar would leave no extra profit. Use about +0.015 to +0.02, and take no step until test 2 is read.
8. **Benter.** All agree: the residual already is the second stage, with market weight 1.000.

## 3. Fix now (S, not a trial)
- `fastloop.PRICE_YEARS`: use the day's year. Same literal in `score_full.py`.
- Test that a `prices_2027` file is read. Add a health alarm on null `gp_bsp_mkt_l1`.
- Without it, 14 live features go stale or null and the February refit gets no January races.
- Correct the STOP text: a market-on-close lay cannot be cancelled.

## 4. Programme
Register each before its run. Unless stated:
- Folds: 2024, 2025, Jan-May 2026, Jun-Sep 2026; 20 seeds.
- Metric: winner log-loss gain a race, paired, 90% interval by day bootstrap.
- Place is read beside it with one discount, fitted on the BSP over earlier folds and used for every arm.
- Nothing live changes before the registered readings of 8, 22 and 23 January.

**1. Are the pit tables point-in-time?** (first)
- Arms: (a) saved card rows, `greyhound/live/card_tables/<day>`, against the nightly rows for the 24 served tables; (b) all 37 tables built to 31 Dec 2024 in a separate store, against today's rows.
- Code: `live.py` cache, `pit.build_tables`, the `compare` function of `cut_check.py`.
- Days: from 24 Nov 2026 (commit e901e508); stored days not verified.
- Pass, per column: at least 99% agree within 1e-3, in races with no withdrawal. A failing column leaves every later arm.
- Compute: no model fit. The nightly build took 17 to 21 minutes in each of four jobs (run 51529575423).

**2. Why did the live residual fail in Aug-Oct 2026?**
- Hypothesis: attributes rewritten after the race inflated the older gain.
- Arms: full recipe; less the 30 trainer-dependent columns (`engine_parity-1`); less those plus sire, sex and age columns.
- Code: `refit_recipe.py`, monthly, Jan 2024 to Nov 2026, 5 seeds. Add missing rates and each feature's distribution, Aug-Oct against Feb-Jul.
- Rule: if the third arm keeps under half the full gain to June 2026, set the expected return from July 2026 on. The trainer columns leave the refit only if the drop is not worse than -0.00005 on Jul 2025 to Nov 2026.
- Expected: the partial trainer drop cost 0.000241.
- Compute: 1h08 to 2h39 a half-year job for two recipes (run 50046514508).

**3. Confirm the pit residual on days it has not been read on.** Needs 1.
- Fold: 1 Oct to 23 Dec 2026, about 11,000 races (3,985 in October, 3,745 in November). Report 12 November on separately: tables were chosen on data to 11 November.
- Arms: current; pit24 (primary, the only servable one); pit37; pit24 dealt at random within the race.
- Code: `residual_batch.py`, `sp_offset._deal_within`.
- Pass: pit24 less current has its lower bound above 0, and the dealt arm shows no gain.
- Expected: about +0.0017, the Jul-Sep level. Standard error about 0.0007, so it passes about three times in four if real.
- Compute: pit37 fits took 2h29 to 3h49, current 24 to 59 minutes (run 50047390916).
- If passed: paper only.

**4. Repaired engine columns, as swaps.**
- Arms: (a) 11 exact duplicates dropped; (b) that plus the coded faults fixed under new names: class term in `times.py`, exact P(best), blank comment as missing, sire without the dog itself, first-sectional ties, handicap sectionals out. Keep `lb_fl1_wins`, which one review drops: it is a top-12 feature.
- Code: `residual_batch.py`.
- Pass: lower bound above -0.00005 for both. Adopt (b) as a gain only if its lower bound is above 0.
- Expected: 0 to +0.0002 (inference). Changes near 0.00013 are detectable, from the trainer-drop interval.

**5. New signal for the residual.** Same batch as 4, same current arm.
- Arms: (a) decayed excess trouble in place of `trouble_mean3` and `trouble_mean6`, keeping `trouble_mean1`; (b) decayed beaten-lengths surprise against the BSP for dog and sire, added; (c) both.
- Code: `pit/trouble.py` costs, `parity.py` windows. Constants fitted before 2024.
- Pass: 95% one-sided bound above 0 after Holm over three arms, positive in at least three folds.
- Expected: no data found.

**6. Lay by net edge.** Best after 2.
- Arms: the live rule; bottom 30% with liability in proportion to (-s - 0.02), no price needed, scaled on past days to the live rule's daily swing.
- Code: stored residuals of run 50046514508, `sp_lay_review.settle`, `trial_count.py`. Include the GBP1,000 day limit. No fit needed.
- Pass, on paired daily Sharpe (log-loss does not apply): 90% lower bound above 0, deflated Sharpe at least 0.95, and Jul-Nov 2026 not worse.
- Expected: 0.350 against 0.276, already seen, so this is development evidence. Ninety paper days give roughly +/-0.12 on the difference and cannot confirm it.

**7. A place model judged against the place SP.**
- Arms: place SP; place SP plus the win residual at a fitted slope; a separate residual trained on placed or not, starting from the place SP.
- Code: `residual_strategies.py` place join, `sp_offset.fit` pattern. Two-place races only. Count place prices in the fit years first.
- Metric: place log-loss a race. Pass: arm three beats arm two with its lower bound above 0.
- Expected: the top2 arm kept +0.0057 over the discounted BSP, but against the place SP no data found. Paper only.

**8. Which table family carries the gain?** Needs 1 and 3 passed.
- Arms: pit24 less one family at a time: ability and figures; times and speed; trials; line, bend and draw; Irish, connections and breeding; card readings; `seq`. Save importances.
- Pass to drop a family: the reduced arm's lower bound is above -0.00005.

## 5. Not in the programme
- **Price path before the off:** the best new data idea, but a last traded price 10 minutes out exists on only 24.4% of lay picks (ledger 1645). Count coverage first.
- **Tonight's track bias:** just under the stop line (nightly SD 0.12 to 0.14 in log-odds).
- **Vacant boxes, residual reshapes, race-level temper, blending the price stack:** null on the verifiers' checks.
- **Price-model gaps (25 and over, first-time runners):** real against the BSP, but no money rides on them.

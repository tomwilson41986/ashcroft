# Predictions and execution: what the eight studies add up to (racing², 24 Dec 2026)

**The answer.** The shape of our prices is close to right. One thing is clearly missing: the model repeats its own miss on the same horse, and nothing corrects it. A one-number correction cuts the price error by 0.0063 (0.3617 to 0.3553), better in every fold and in every price band. A second, small change to the blend adds 0.0010 on top. Neither has been read against the morning market, so no pounds are claimed. In execution, fix the replay's fill fault first, because the replays behind our recent execution choices use it.

- Test window: out-of-sample runners, 29 Mar 2025 to 27 Mar 2026 (folds 1 to 4: 118,558 runners, 12,923 races), unless stated. It has been used for about 135 iterations.
- Error is the mean absolute log(price / BSP). Brackets are 90% intervals. Cross-entropy (CE) is per race, times 1,000; the gap from our price to the BSP book is 67.1.
- "Mine" marks figures I computed in `rev/synthesis_a/` (`stack.py`, `mech.py`, `final.py`, `parity.py`). `rev/` is `rev/`.
- I read no row from 28 Mar 2026 on, and no live day.

## 1. The owner's questions

### Can we improve the distribution of our predictions?

Yes, by adding information, not by bending the curve. The changes stack almost fully (mine):

| Change to the served price | Error | By fold | CE | Brier skill |
|---|---|---|---|---|
| Blend weight by price, not rank | -0.0009 (-0.0011 to -0.0007) | -10, -4, -10, -15 (x0.0001) | -0.21 | not resolved |
| **Horse's own miss memory** | **-0.0063 (-0.0067 to -0.0060)** | -48, -65, -63, -84 | **-1.55** | **+0.0012, resolved better** |
| Both | -0.0073 (-0.0077 to -0.0069) | -58, -69, -75, -99 | -1.78 | +0.0012, resolved better |
| Blend weight, on top of the memory | -0.0010 (-0.0012 to -0.0008) | -10, -5, -11, -15 | -0.24 | not resolved |

`scripts/compare_oos_runs.py` returns "The variant replaces the default" for the memory alone, for both together, and for the blend change on top of the memory. About 0.0012 of the memory's gain is price level. With a level on both arms it is -0.0051 (-0.0054 to -0.0047), so plan on -0.005.

**Curve and fit.** Leave them. Power, spline, isotonic and race-temperature maps either fail Brier skill or gain at most about 0.2 of the 67.1 CE gap.

**Short prices.** Not biased in the way the BSP table suggests. Cut by BSP under 3, we look 0.187 too long. Cut by our own price under 3, we are 0.047 too short in the log, and 1% to 2% too short as a probability. The first cut is regression to the mean. What helps is the memory: under 4.0 it takes 0.0036 (0.0028 to 0.0044) off the error, better in 4 of 4 folds. The blend change gives nothing there (mine).

**Long prices.** Not too short in the sense that matters for a back closed at the SP. As a probability, our 24 to 200 prices are 4.2% too long (3.4% to 5.1%), and 1.9% in the latest fold. That is over all runners, not the ones we back. About 94% of the error at 24 and over could not be removed by any remapping tried.

**Error by our price** (mine; "level and cap" is one factor plus a cap at 1000):

| Our price | Runners | Served | With both changes | Both, plus level and cap |
|---|---|---|---|---|
| Under 4 | 11,437 | 0.2218 | 0.2180 | 0.2184 |
| 4-8 | 25,738 | 0.2776 | 0.2729 | 0.2722 |
| 8-16 | 30,805 | 0.3358 | 0.3296 | 0.3268 |
| 16-24 | 13,970 | 0.3861 | 0.3776 | 0.3717 |
| 24-50 | 16,830 | 0.4371 | 0.4277 | 0.4216 |
| 50-120 | 9,993 | 0.5236 | 0.5131 | 0.5060 |
| 120+ | 9,785 | 0.4976 | 0.4848 | 0.4509 |

### Where are the gaps?

1. **The model does not learn from its own misses.** Retraining does not cure it. Misses on races already in the model's training data still carry, with a slope of 0.48 to 0.87 by fold; misses since the last fit carry 0.62 to 0.72 (mine). The gain is as large two weeks after a fit as three months after.
2. **Thin public form.** Maidens, novices, bumpers and beginners' races: error 0.452 against 0.323 elsewhere (mine). The memory takes 0.006 off both groups, so it does not close this gap. The market is weak there too (race-types-1022). Closing it needs data we do not hold, point-to-point results first. Size of the gain: no data found.
3. **Irish bumpers.** Under our 6.0, the probability ratio is 0.927 (0.908 to 0.946), so we are too short. British bumpers are not resolved.
4. **Not gaps of their own:** Ireland as a whole, race class, tracks, big-field handicaps, chases.

### Execution: anything to improve?

The rule is sound. The guard on our raw price, the SP lay and the GBP4,000 limit should stay. Four things are open:

- the replay's fill fault, which has to be sized before any new replay is believed;
- more money early (six hours or more before the off), the strongest arm not yet adopted;
- reading more than three price levels;
- a tilt in expected CLV that the simulated draws add.

Stakes are not limited by risk. They are limited by how much early money is on offer.

### Blending with the market, as Benter did?

We already do it. Stage 1 is our price; stage 2 blends it with the market now.

- **Target.** The BSP is the right one. Each race tells us as much as about 28 to 39 races of results would.
- **At the off** our price adds nothing about who wins: weight 0.013 (se 0.024) beside the BSP's 0.986. Closing at the SP is right.
- **In the morning** the blend matters. The improvement already found is the mid price and the spread (CE 48.9 against 68.1 served at 05:16-05:40, second-stage-1221). It is frozen in spread-close-forward-1222 until 1 March. Leave it.
- **What is left for us** is a better first stage. With the market held still, the memory moves expected CLV by a point or more on 49% of runners, including 45% of those at 3 to 8. The blend change does so on 18%, and 6% at 3 to 8 (mine; arithmetic with the served weights, not a profit).
- **One Benter idea is untested here:** a results-trained model in the place market. Its edge over the win BSP is 0.0005 a runner in placed log loss, a quarter of the first claim. The place SP's own lead is 0.0013, so expect little.

## 2. What to do, in order

### Before racing on 26 December (no test needed)

| Action | Why | Source |
|---|---|---|
| Refuse a card that repeats the day before, then use the Betfair fallback | 23 Dec priced 22 Dec's card and no check caught it | no-racing-1223; `predict_bfsp_today.py:576-585` |
| On the night of 25 Dec, check that Betfair's recorded card for the 26th exists | The card site refused the login on 24 Dec. The fallback ran but had no recorded card to read | GitHub run 51500245076 |
| Decide whether the greyhound lay runs that morning | Funds were GBP3,412 on 23 Dec, under the horses' GBP4,000 limit | account-day-1223 |

### The ranked list

"Today" means a read-only run on GitHub Actions through `research-query.yml`, once its ledger line is written. None has been run on real data. All the scripts compile.

| # | Do | Size | Registered test | Today? |
|---|---|---|---|---|
| 1 | **Horse miss memory** | -0.0063 raw, -0.0051 without level. Pounds unknown | A below | Yes |
| 2 | **Fix and size the replay's fill fault** | GBP24 matched where 12 was on offer, on a made-up book. Real size unknown | B | Yes |
| 3 | **Blend weight by price** | -0.0009 alone, -0.0010 on the memory. None under 4.0 | C | Yes, but not fresh evidence |
| 4 | **More money 6 hours or more out** | +GBP13.96 a day (7.75 to 20.73) on faulty fills. Plan on GBP4 to 9 | D | Yes, after its reading is changed |
| 5 | **Ladder of 6 or 10 levels** | No data found. Betfair's request limit would need smaller batches | E | Yes |
| 6 | **Expected CLV without the draws** | At the live sigma, 1.9% too high at 13+ and 0.8% too low under 5. Sign in pounds unknown | F | Yes, after a repair |
| 7 | **Level and cap, as a separate column** | -0.0068 (-0.0072 to -0.0065). Worse under 4 by 0.0025. No pounds | Owner's choice | No test needed |
| 8 | **Probability-weighted blend as the closing model's input only** | CE -0.64 alone, -0.58 on the memory; error 0.0045 worse | G | Yes, but only after 1 |
| 9 | **Beaten-lengths model against the place SP** | 0.0005 a runner against the win BSP | H | After two fixes |
| 10 | **Second seed of the three members** | At most -0.0008 on top of 3. Its real use is a noise figure for the blend | Research loop, `loop_iter136_seed7.json` | Yes, 24 fits |

**A. Memory: `miss-memory-live-1224`** (new: `rev/synthesis_a/miss_memory_live_1224.py`). Constants frozen from the development folds; one rule. It uses the live record from 1 Oct, with the first 28 days as warm-up, and scores 29 Oct to 21 Dec 2026. Those days played no part in building the memory.
1. Price: error at least 0.0007 lower, the 90% day interval below zero, Brier skill not resolved worse.
2. Market: the served closing forecast's CE at 05:16 is lower, day interval below zero. This asks whether the market already knows it.
3. Money: the live rule replayed with level-by-level fills. GBP a day above zero with its interval, and the last 20 days of the same sign. The 0.95 deflated Sharpe still decides adoption.

- If 1 passes alone, it is a price change for the owner under his 18 Nov rule. If 2 fails, claim no money.
- Power: the development error difference has a day-to-day sd of 0.004, so about 50 days gives a half-width near 0.001 (mine).
- Run `rev/gaps/miss_memory_1224.py` beside it. It adds trainer, jockey and sire memories, pounds beaten (the owner's first outcome) and the 2025-26 morning price. It stakes GBP250 without the guard, so its CLV is not the live rule's.
- Before serving: refit the all-weather correction on the new price, and fix one form of the memory (race-centred, slope 0.747).

**B. `rev/execution/ci/execution_fill_and_sizing_1224.py`, part A.** Old fills less corrected fills, GBP a day, with real fills beside. Descriptive. Then add a line to spread-close-forward-1222 so the corrected figure prints beside the registered one in March. Its registered reading does not change.

**C. `rev/blend/blend_weights_1224.py`, part A.** Pass: error at least 0.0007 lower on the flat and all-weather and over jumps, interval below zero, Brier skill and concordance not resolved worse; CLV printed. The window has been read, so a forward shadow must follow. That needs each member's price saved every day, which is not done now. **Start saving them.** On the development spread, about 35 to 40 race days would settle it (mine). Serve it with the memory, so the all-weather refit is done once.

**D. Same script, arms C and AC.** The draft reading pools the 59 days that chose the arms and would pass half the time with no real effect. Use instead: the interval above zero on 29 Nov to 21 Dec alone, on corrected fills. Those days have only about a 44% chance of showing a real GBP9.40 a day, so otherwise register a forward replay. Drop the sizing arms K1 and K2.

**E. `rev/execution/ci/deep_ladder_1224.py`.** Pass: 6 or 10 levels less 3 in GBP a day, day interval above zero, the last 15 days of the same sign. Two rules. Count the gaps in the stream before trusting a day.

**F. `rev/uncertainty/ev_draws_replay_1224.py`.** Judge it on part B (GBP a day through the trader's code), because part A drops later non-runners the trader could not know about. Drop part C, which repeats race-types-1022. Do not edit `race_expected_clv` before 1 March: the forward test uses it as its base arm.

**G. `rev/curve/member_logit_close_1224.py`.** Add a flat 0.75 arm and a least effect, and require paired GBP a day above zero. Apply the memory to every arm. gate-clv found a similar change level on bets.

**H. `rev/benter/figure_second_stage_1224.py`.** Add a Harville term, a no-information placebo and the archive fallback for missing place rows. Pass: both its registered rules.

### Tidy-ups that protect later results

- `scripts/research_loop.py:86` stops scoring at 1 Apr 2026, but the holdout starts on 28 Mar. Iteration 135 scored 1,208 holdout-dated runners. Correct the constant and note it in the ledger.
- Compare two prices with the same level on both. A flat 5% rise passes today's rule. None of the seven past pairs rescored changes verdict.
- Print the BSP's share of the book over ours, by our price band, beside the error.
- Price ranges, if wanted: price band times handicap or not covers 80.6% at a nominal 80%. For reports, not for stakes.
- Give the UK runner its own label, and renew the email password (the settle email has failed since 30 Oct).

## 3. Where the studies disagreed, and what settles it

| Conflict | Settled by |
|---|---|
| **Long prices: too short or too long?** | Both, on different measures. The typical BSP is longer than ours; the average of 1/BSP is higher. CLV depends on the second. So a longer tail suits a display column only. |
| **Blend by price (error) or by probability (CE)?** | The price weight improves both measures. The probability weight gains three times as much CE but adds 0.0045 of error. Price weight for the served price; probability weight only as a possible closing-model input. The memory is worth more than either and works on both. |
| **Is the blend change a short-price gain?** | No. Under 4.0 it is -0.0001 (-0.0003 to +0.0001) (mine). |
| **Does the memory help short prices?** | Yes over all races: -0.0029 (-0.0038 to -0.0019) under 3.0 (mine). The "nil" reading was for chases only. |
| **Do the draws help or hurt?** | It depends on the price fed in. On the served price they lower CE by 0.15, because they push the same way as its tail error. After a one-number CE fit they raise it by 0.07 (0.03 to 0.11) (mine). The live closing model is CE-fitted, but on January to March data. Only test F can say. |
| **Loosen the all-weather guard?** | No. The 285 real fills a corrected guard would have refused closed at -5.77% (live-aw-guard-1207). |
| **Put the level in the guard elsewhere?** | No. At our raw price the rule's stakes already break even (+0.32%, 0.27 to 0.37). |
| **Does a variance-based stake pay?** | No. The +6% needs bigger bets at 6 to 25 than are on offer. With no bet larger than now, it is 0%. |
| **Would a new price spoil the forward tests?** | Not on their wording. spread-close-forward-1222 allows it (its caveat and the 22 Dec amendment). The top-up and 08:00 tests are void only if the window, bar, guard, cap or stakes change. The note is still required. |
| **Add CE to the pass rule?** | It is a change to the owner's rule, so his decision. Brier skill already stops plain stretches. It would matter for corrections fitted to the error, including the all-weather one. |

## 4. Closed: do not reopen without new information

**Price shape:** power, linear, spline, isotonic and temperature maps; tail-only slopes; a short-price second model; a separate short-price level; segment corrections for Ireland, evening, maidens, bumpers, class or track.

**Blend:** constant weights, linear pools, medians, trimming, weights by field size or favourite gap, richer gates.

**Second stage:** fitting to results; fitting to the price after reductions; weights by race type; our own uncertainty as an input or a stake filter; holding any back to the result.

**The figure member** as a win-price member: its gain is about the size of a plain 3% stretch, with Brier skill worse.

**Execution:** overnight starts, resting orders, exits before the off, higher top-up bars, pricing non-runners at entry, a higher day limit, stakes by variance. The overnight and top-up bar results came from replays with the fill fault, so their sizes are uncertain.

**Wait for their dates:** two top-ups at most (7 Jan), all-weather as served (7 Jan), all-weather top-up guard (8 Jan, cannot pass as registered), 08:00 cutoff (15 Jan), spread-aware close (1-2 Mar).

## 5. Not checked

- Anything against a morning price, a recorded book or in pounds. None is held here.
- My live-record script ran end to end on the repository's toy days only. Its memory matches my development code exactly. Its replay corrects our own ladder fills but still books the real trader's fills at the best back, in both arms alike.
- The live days of October to December fall after the 28 March holdout date. The ledger reads them routinely (price-level-live-1130, spread-close-replay-1221), but the brief's wording forbids it to agents. **The lead should confirm before running A.**
- The memory on top of the all-weather correction, and pounds beaten as an outcome.
- Seed noise: every interval holds the fitted models fixed.
- The number of rules: 859 horse rules are counted now, before any line above is added.

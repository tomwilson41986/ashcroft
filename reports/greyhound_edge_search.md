# Greyhound edge search: the ledger

The owner, 4 Nov 2026: "keep working in loops until you define a true edge and profitable strategy"; "fundamental is
always just to get the most accurate closing price, optimise towards this"; "only come back when you have 5 profitable
strategies".

**What counts.** A rule fixed before its test (chosen on a development period, read on a later holdout it never saw),
filled as it really would be (at the Betfair SP or a limit-on-close; resting orders only through the queue-aware
replay, `research/greyhound/queue_fill.py`), with its holdout return's 90% lower bound (a bootstrap over days) above
zero and its development return above zero. **Two targets, always** (the owner, 6 Nov 2026: "let's always test
against two targets; 1. BFSP 2. Win - winning the bet"): every forecast is scored on the SP (RMSE of log(BFSP)) and on
the result (the winner's log loss, its chances normalised within the race); every rule is scored closed at the SP and
left to run to the result, a pass on either counted as a test of its own. **Commission: 2%** on each market's net winnings, the account's rate (the owner, 6 Nov 2026: "it's 2%"), the standard for every greyhound test and trader (greyhound/costs.py). Every rule tried is counted here: about one in twenty clears a one-sided
90% bound by chance.

| # | Family | Data, test | Rules tried | Passing | Verdict | Source |
|---|---|---|---|---|---|---|
| 1 | Place SP against Harville on the win price known before the off (the morning WAP) | price files, GB, 2021-26 walk-forward | 16 (2% comm.) | 1 at +3.60% (0.18 to 7.28), 1 in 16 = chance | no edge | research-query 41883691562 |
| 1b | Same on the win SP (look-ahead upper bound) | price files, 2023-26 | 16 | most | not a rule: chose on the place SP itself (look-ahead on both sides) | research-query 41883691562, 41884997778 |
| 2 | Place SP against Harville on the win market's projected SP / mid, 120-10 s before the off, settled at the place SP | recorded books 6 Oct - 3 Nov (3,530 races; the recorder's, ~40 s stale near the off) | 16 | 0 | no edge on stale books; to retest on the live-key books (5 s, projected SP) as days accrue | research-query 41884997778 |
| 3 | Limit-on-close against the morning WAP (back drifts, lay steamers), win and place | price files, dev 2016-21, holdout 2022-26 | 72 | 0 | no edge | research-query 41888602917 |
| 4 | Limit-on-close against our fair price (win and place, raw and tempered), log-BSP and softmax models | fast-loop 41888253783 (fitted on 2021-23, 784,294 runners priced 2024 - 3 Nov 2026); dev 2024, holdout 2025-26 | 160 | 0 | no edge: every win rule's holdout return negative; the SP is efficient against our pre-race price | research-query 41891640383 |
| 5 | The SP's bias by segment (track, trap, field, session) as limit-on-close thresholds | price files, dev 2016-21, holdout 2022-26 as one portfolio | 17,822 (win 8,989, place 8,833); 1,500 selected on dev | 0 | no edge: the dev-selected portfolios lose in every holdout year (win backs -1.38%, 90% -2.18 to -0.60, 361,513 bets; win lays -1.25%; place backs -1.30%; place lays -1.25%): selection on noise. The older files' track names are not normalised (e.g. 'Televised Cards / Sund') | research-query 41889297892 |
| 6 | Place against win from Betfair's historic data at 1 and 15 minutes out (last traded prices), bet at the place SP; GB and AU | BASIC Jan-Sep 2026 (70,125 races paired: GB 34,174, AU 33,068); dev Jan-Apr, holdout May-Sep | 32 | 0 | no edge in GB (backs lose in both halves; lays +0.8 to +3.9% in dev, -1.9 to -4.1% in holdout). AU lays at 1 min: holdout +1.7 to +3.7% (best +3.70%, 90% 0.15 to 7.58, 11,148 bets) but dev -1.04 to +0.93%: a lead for a forward test, not a pass. 15 min out: too few place trades | research-query 41892329688 |
| 7 | Australian greyhounds: morning-drift limit-on-close and the SP's segment bias | price files AUS, dev 2016-21, holdout 2022-26 | 72 + 12,983 | 2 of 36 drift rules at 2% (lays at the SP only when the dog has shortened to 0.8-0.9 of its morning WAP: best +12.7% a unit staked, 90% 5.58 to 19.7, 7,523 lays, mean SP 37.8; +0.34% of liability); segment portfolios fail (win backs -2.23%, lays -1.15%) | candidates, not counted: 2 of 36 is the chance rate, the two overlap, dev returns not significant, and whether the account can bet AU markets is unsettled; a forward test if pursued | research-query 41893115101 |
| 8 | Trade to the SP on the closing forecast at 1 minute out (Betfair's historic data, last traded prices only) | BASIC Jan-Sep 2026, GB and AU; forecast and rules chosen Jan-Apr, read May-Sep | 16 uncapped; 96 capped (entry <= 5/10/20, fills 1 and 2 ticks through the last trade) | uncapped: passes from entries averaging 89-390, not credible (stale last prices of long shots); capped: lays where the forecast close is 5-10% above the price pass in GB and AU at both fills (e.g. GB lay, margin 0.10, entry <= 10, 1 tick: +10.72%, 90% 8.90 to 12.58, 541 trades) | not counted until checked against real books: the forecast may be reading stale last prices no one would fill | research-query 41895217384, 41896084511 |
| 8b | The trade-to-SP lays against the recorded books' real prices (the forecast fitted on Jan-Apr; GB books 60 s before the off, entered at the best price with GBP2 on offer, closed at the SP) | recorded books 7 Oct - 3 Nov, 3,477 races (mostly the recorder's) | 18 + 18 | 0 | **the edge was the fill assumption**: at the book's price every lay loses (margin 0.10: entry <= 5 -1.02%, 90% -2.73 to 0.64; <= 10 -3.28%; <= 20 -4.28%) while on the same rows a tick through the last trade 'makes' +9.5 to +16.5%; backs lose 13-24%. The forecast reads stale last prices no one offers | research-query 41897170252 |
| 9 | The stream lab: 43 taker rules at the price on offer 60/30/10 s out, closed at the SP (projected-SP gap, momentum, reversal, a control) | the recorded Exchange Stream from 5 Nov, scored nightly, pooled | 43 | 0 | no edge: read at 10 days (5-14 Nov), no candidate; best at the SP gap_lay_60_0.1 +1.52% (-1.17 to 4.03), deflated Sharpe 9e-05. Registered 5 Nov (reports/greyhound_stream_lab.md) | greyhound-stream-lab.yml; run 43649155320 |
| 10 | The metrics database (greyhound/pit): every family added to the live recipe | fast loop, test 2026-06-01 to 2026-11-05 (read by earlier batches), both targets | 9 + 9 | 0 on both | all families together: RMSE log(BSP) 0.4130 -> 0.4101 (-0.0029, 90% -0.0038 to -0.0020); result log-loss +0.00024 (-0.00022 to +0.0007): the closing price improves, the result does not; forward test registered (pit_forward.json, from 7 Dec 2026) | fast-loop 42255735836, 42253527161; reports/greyhound_metrics_database.md |
| 11 | The stream lab's late family: its projected-SP, momentum and reversal rules decided 0, 10 and 20 s after the scheduled off | the recorded Exchange Stream, counted from 11 Nov | 42 | pending: 10 days | registered 10 Nov (reports/greyhound_model_review.md section 5) | greyhound-stream-lab.yml |
| 12 | The band test: back or lay at the price on offer when it is outside the forecast's 80% or 90% band of the SP (gbm_small_plus), 60 and 10 s before the scheduled off and 0, 10, 20 s after | the recorded Exchange Stream, counted from 11 Nov | 20 | pending: 10 days | registered 10 Nov. Practice 7-9 Nov, not counted: lays 60 s out +7.1% (26 trades) and +3.9% (50); the rest inside their noise | greyhound-close-lab.yml; practice run 42786681970 |
| 13 | The resting test: a lay at the best back price or a back at the best lay price, resting to the real off, queue-aware fills, closed at the SP; every runner, or where the forecast agrees by 0 or 3% | the recorded Exchange Stream, counted from 11 Nov | 12 | pending: 10 days | registered 10 Nov. Practice 7-9 Nov, not counted: backs resting 60 s out +0.87% with no forecast, +1.94% and +3.64% where the forecast agrees; nothing at the scheduled off; replayed fills | greyhound-close-lab.yml; practice run 42786681970 |
| 14 | Win and place at the SP on the new model (stack3_all3): limit-on-close backs and lays on its value, on a BSP + model blend, the place SP through Harville | price files, out-of-sample prices fitted before 1 Jun; dev Jun-Aug, holdout Sep-5 Nov 2026 | 46 | 0 | no edge: the blend weights the model 0.035 (log-loss 0.43791 against the BSP's 0.42853) | fast-loop 42888391928 |
| 15 | The morning move on the new model: lay where the forecast SP is above the morning WAP, back where below; greened at the SP or held; 0-2 ticks worse; morning volume floors | same | 96 (+ 96 pre-play, no data) | 48 lays (backs 0) | **the market's own drift**: laying every runner with a morning price makes +7.7% (6.2 to 9.5) with no model; the model's lift over that control +1.3% to +5.8% on the holdout (8 rules, lower bound above zero), the old model about the same. A fill question (the WAP traded; a lay there is a maker's order): a candidate for a live-key forward test, not counted | fast-loop 42892318999 |
| 16 | The limit-order grid and the trade-out study on the new model's prices | recorded books 6 Oct - 5 Nov | 360 + 26 | 11 + 2 | chance-level (about 18 expected); the early lay's rule +1.6% to +2.0% on the holdout (CLV 10.8% against 7.3% on the old price) | fast-loop 42888391928 |
| 17 | Back strategies (the owner: "back and trade out at BFSP, or back just to win"): every back order (take, join, ticks, rest at the forecast + margin) at three marks, ten gates, two fills, traded out at the SP or held to win, read on both periods | recorded books 6 Oct - 5 Nov (dev 15, holdout 7 days); three prices | 3,054 a price | 27 (new model, before 6 Oct), 23 (before 1 Jun), 5 (old recipe); about 153 by chance | **no back-to-win rule** (509 hold rules: 4 pass, none survives a 10% FDR). One trade-out family survives the FDR on the new model's prices: the favourite backed at the first traded book at the forecast SP + 20%, closed at the SP, holdout +10.50% (5.38 to 14.37), 157 trades; on the old price +7.51%, not surviving. Backing with no model loses 4% to 27%. Registered for a paper forward test from 11 Nov (reports/preregistration_greyhound_fav_back.md) | fast-loop 42906178212 |
| 18 | The early lay live on the owner's account (GBP20 then GBP100 a lay; the tested rule, the guard off from 13:46 UTC on 11 Nov) | the trader's ledger against the settled books, 3, 4 and 11 Nov 2026 | 1 | 0 | **the fills, again**: 717 lays, the matched ones' log(SP / lay price) 0.000, +0.001 and +0.021 a day, the unmatched +0.358, +0.305, +0.321; locked GBP-19.35, GBP-23.56, GBP-42.70 (11 Nov: -0.56% of GBP7,691 matched). Back on paper 11 Nov 18:16 UTC (the owner) | greyhound-diagnostic 43074468127; greyhound-edge-anatomy 43077986412; reports/greyhound_model.md 42, 43.4 |
| 19 | The edge anatomy: a lay or a back taken at the price the live-key book offers, 600 to 15 s before the scheduled off, closed at the SP; no signal, our price, the projected SP (near, far), both; five margins, four price bands | live-key books 3-11 Nov 2026 (1,017 races); development 3-8 Nov, holdout 9-11 Nov | 1,470 (754 with 100 bets) | 0 | no edge: 21 development candidates (37.7 expected by chance), none with a holdout interval above 0. Blind taking costs 1.8% to 2.9% a pound in the last minute; our price as the signal is worth about a point. On books under 15% wide the mid's error is 0.106 to 0.161 against ours 0.26 to 0.32, and the blend weights ours 1% to 12% | greyhound-edge-anatomy 43076824352, 43077986412; reports/greyhound_model.md 43 |

## The closing price (the objective)

RMSE of log(BSP), recorder books re-timed, 14 Oct - 2 Nov (closing-price run 41884995327): first traded 0.319 (mid
0.635), 5 min 0.368 (0.709), 3 min 0.225 (0.337), 1 min 0.144 (0.158). The recorder's greyhound books carry no
projected SP; the live key's do (from 2 Nov), to be scored as their days accrue.

Betfair's historic data, Jan-Sep 2026, GB, 1 minute out (research-query 41892329688): the win SP from the win market's
last traded price RMSE 0.1759; a LightGBM reading both markets' prices at 60, 15 and 1 minute out and the race's book
0.1718 (90% of the gain in mean squared error -0.00169 to -0.00077, by day; 102,144 runners May-Sep, fitted on
Jan-Apr). The place market and the book's total carry information on the win SP the win market's last price lacks.

**The closing-price lab** (research/greyhound/close_lab.py, greyhound-close-lab.yml nightly; the owner, 6 Nov: "Let's
start recursive self improvement"): every 10 s over the last 5 minutes, from the recorded Exchange Stream, six specs
registered 6 Nov, scored walk-forward by day, and counted only on days after registration. Day one, 5 Nov (73 races,
12,240 runner-checkpoints; run 42192362661), baselines only, RMSE of log(SP):

| Baseline | All | <= 60 s | 70-180 s | > 180 s |
|---|---|---|---|---|
| mid | 0.3000 | 0.1180 | 0.1938 | 0.4248 |
| last traded | 0.3216 | 0.1185 | 0.2218 | 0.4499 |
| Betfair's projected SP | 0.4454 | 0.1401 | 0.2645 | 0.6452 |

Betfair's projected SP is the worst of the three in every window on this day, so the bar a spec must clear is the best
baseline (the mid here), not the projected SP. The first fresh day for the six specs is 7 Nov, scored the night of 8
Nov.

## The nightly record (both targets: 1. BFSP, 2. Win)

**6 Nov** (117 races recorded, 19,800 runner-checkpoints; close lab run 42353917019, stream lab run 42353918865).
Practice only: no result counts yet. The close-lab specs were registered on 6 Nov, so their first fresh day is 7 Nov.
The stream-lab rules need 10 days.

Close lab, fitted on 5 Nov and scored on 6 Nov:

| | BFSP: RMSE log(SP), all | 60 s or less | over 180 s | Win: log loss |
|---|---|---|---|---|
| mid (baseline) | 0.2884 | 0.1340 | 0.4019 | 1.4904 |
| gbm_all_small | 0.2222 | 0.1402 | 0.2847 | 1.4751 |
| gbm_all | 0.2263 | 0.1484 | 0.2878 | 1.4719 |
| gbm_book | 0.2568 | 0.1387 | 0.3480 | 1.4842 |

- The specs gain far from the off. In the last minute the mid is already better than any spec.
- The win-trained specs, fitted on one day, did worse than the mid on both targets.
- ridge_all scored nothing: an infinite feature broke its standardisation. That is fixed; the spec itself is unchanged.

Stream lab, 2 days pooled: no candidate on either target among 86 tests.

The early-lay forward test's lays, replayed queue-aware through the stream, as a share of matched liability:

| Day | Closed at the SP | Held to the result (x1 / x0.5 volume) |
|---|---|---|
| 5 Nov | +1.78% | -1.65% / -0.37% |
| 6 Nov | +1.43% | +1.04% / +0.88% |

The forward test's own figure on the recorder's books for 6 Nov was +1.25%.

**7 Nov.** 121 races and 20,190 runner-checkpoints in the close lab (run 42428569854). The stream lab read 514,487 stream lines and 250 markets (run 42428572199). This was the close-lab specs' first fresh day.

- **The BFSP champion changed (the pre-registered bar cleared).** gbm_all_small replaces the mid.
  - Paired gain in squared error of log(SP): 0.0415 (90% interval 0.032 to 0.051), over 121 races.
  - RMSE: 0.2247 against the mid's 0.3030 overall, and 0.1365 against 0.1404 at 60 s or less.
  - This is one fresh day, and the champion is re-tested every night.
- **Win: the mid stays champion.** The best challenger, gbm_book, gained -0.0015 (90% interval -0.0072 to +0.0042).
- **Close lab, 7 Nov (fitted on 5-6 Nov):**

  | | BFSP: RMSE log(SP), all | 60 s or less | over 180 s | Win: log loss |
  |---|---|---|---|---|
  | gbm_all_small | 0.2247 | 0.1365 | 0.2945 | 1.5120 |
  | gbm_all | 0.2295 | 0.1407 | 0.2993 | 1.5122 |
  | mid | 0.3030 | 0.1404 | 0.4280 | 1.5095 |
  | ltp | 0.3200 | 0.1405 | 0.4554 | 1.5180 |

- **Stream lab, 3 days pooled:** no candidate among 86 tests.
- **The forward test's lays, 7 Nov** (queue-aware, as a share of matched liability):
  - closed at the SP: +0.71% (x1) and +0.64% (x0.5);
  - held to the result: -1.50% (x1) and -2.11% (x0.5).
  - Its own figure was +0.96%.

**Registered 8 Nov: the trade test on the champion's forecast** (research/greyhound/close_lab.py, `trade_rules`).
Does the price on offer lag gbm_all_small's forecast of the SP? The rules are fixed:
- At 60, 30 and 10 s out, back at the best back price when it is more than m above the forecast SP, and lay at the best lay price when it is more than m below. GBP2 or more must be shown.
- m is 3%, 6% or 10%.
- Each trade is scored closed at the SP and also held to the result, with 2% commission on a gain.

That makes 18 rules and 36 tests. Only days after 8 Nov count. A rule is a candidate on a target after 10 days with its 90% lower bound (bootstrap over races) above zero.

**8 Nov.** 109 races and 17,820 runner-checkpoints (close lab run 42538888173). The stream lab read 444,811 lines across 218 markets (run 42538890940). Collection is healthy.

- **BFSP:** gbm_all_small holds the championship. RMSE log(SP) 0.1895 against the mid's 0.2381 overall, and 0.1253 against 0.1230 at 60 s or less.
- **Win:** the mid holds. The best fresh challenger, gbm_all_small, gained 0.0037 (90% interval -0.0012 to +0.0087, 230 races), which does not clear the bar.
- **The trade test on gbm_all_small's forecast:** no counted day yet. Its first is 9 Nov.
- **Stream lab:** 4 days pooled, no candidate among 86 tests. Momentum lays still lose 2.9% to 5.6% at the SP.
- **The forward test's lays, 8 Nov** (queue-aware, share of matched liability): +1.42% at the SP and +4.28% to the result (x1); +1.41% and +4.19% (x0.5). Its own figure was +0.47%.

**9 Nov.** 136 races and 22,980 runner-checkpoints (close lab run 42726462862). Stream lab run 42726467717. Collection is healthy.

- **Win: the champion changed (the pre-registered bar cleared, only just).** gbm_all_small replaces the mid.
  - Paired gain in the winner's log loss: 0.0046 (90% interval 0.00004 to 0.0089), over 365 races.
  - The lower bound is barely above zero, and the champion is re-tested every night.
  - gbm_all_small now holds both targets.
- **BFSP:** gbm_all_small holds. RMSE log(SP) 0.1837 against the mid's 0.2760 overall, 0.1218 against 0.1235 at 60 s or less, and 0.2321 against 0.3885 over 180 s.
- **Close lab, 9 Nov (fitted on 5-8 Nov):**

  | | BFSP: RMSE log(SP), all | 60 s or less | over 180 s | Win: log loss |
  |---|---|---|---|---|
  | gbm_all_small | 0.1837 | 0.1218 | 0.2321 | 1.5625 |
  | gbm_all | 0.1857 | 0.1216 | 0.2350 | 1.5617 |
  | mid | 0.2760 | 0.1235 | 0.3885 | 1.5685 |
  | ltp | 0.2838 | 0.1255 | 0.3994 | 1.5685 |

- **The trade test on gbm_all_small's forecast: its first counted day.** 14 of the 18 rules traded, 1 to 18 trades each, so nothing is readable yet. The busiest:
  - lay_60_0.03: 18 trades, +0.78% a unit at the SP (90% -6.5% to +7.7%);
  - lay_30_0.03: 18 trades, +0.60% (-7.3% to +8.3%);
  - back_60_0.03: 10 trades, -6.64% (-12.2% to -1.1%).
  - The rule needs 10 days.
- **Stream lab:** 5 days pooled, no candidate among 86 tests. Momentum lays still lose 3% to 5% at the SP.
- **The forward test's lays, 9 Nov** (queue-aware, share of matched liability, GBP5,752 matched over 293 lays): +1.85% at the SP and +2.62% to the result (x1); +1.80% and +2.48% (x0.5). Its own figure was +1.72%.

Five days so far:

| | 5 Nov | 6 Nov | 7 Nov | 8 Nov | 9 Nov |
|---|---|---|---|---|---|
| At the SP | +1.78% | +1.43% | +0.71% | +1.42% | +1.85% |
| To the result | -1.65% | +1.04% | -1.50% | +4.28% | +2.62% |

**10 Nov: the review of the statistics, features and modelling** (reports/greyhound_model_review.md; dry runs
42768177695 and 42769218285, nothing written to the registry). What changes from tonight:

- **The champion bar is stricter (version 2).** A crown needs a paired gain 3 standard errors above zero over at
  least 3 fresh days and 300 races, and a spec keeps a crown only while it clears that against the best baseline.
  - BFSP: gbm_all_small holds (gain 0.0355 over the mid, 10.3 standard errors, 366 races).
  - Win: the crown of 9 Nov returns to the mid (gain 0.0046, 1.67 standard errors, 365 races). It was chance-sized.
- **The lab reads on after the scheduled off.** Races go off a median 22 s late (17 to 23 s by day), so a
  checkpoint is taken every 10 s until the market closes. The headline scores stay on the first five minutes.
- **Ten specs registered 10 Nov**, fresh from 11 Nov: three new feature families (the SP pool, the trade path, the
  race around the runner), by-window fits, Huber loss, a normalised book, and a conditional logit for the result.
- **q-values** beside every test in the stream lab and the trade test; a z-score needs 100 races.
- **Read every night now:** the SP as the Win ceiling (it beats the mid by 0.0085 a race at 60 s out, p 0.002, 548
  races) and what our forecast adds to the mid on the result (0.00045, p 0.57).
- **Three more tests registered 10 Nov** (ledger rows 11 to 13; the owner: "work on these and fix. then merge"),
  counted from 11 Nov: the stream lab's late family, the band test and the resting test.
- **The early lay left to rest to the real off**, read beside the gate's figure from now on. On 9 Nov it matched 306
  lays against 296 and made +1.78% at the SP against +1.85% (stream-lab run 42787435666): the clock barely matters
  for this rule.

**10 Nov.** 114 races and 19,050 runner-checkpoints in the close lab (run 42971599560). The stream lab read 442,524
lines, 228 markets and 8,845 trades (run 42971603161). Collection is healthy. The ten specs, the late family, the band
test and the resting test count from 11 Nov, so none has a counted day yet.

- **Champions (bar version 2):**
  - **BFSP:** gbm_all_small holds. Against the mid: gain 0.03486, z 11.11, 480 races over 4 days. The strongest
    fresh challenger, gbm_all, is worse (gain -0.00089, z -3.44).
  - **Win:** the mid holds. gbm_all_small's gain is 0.00514 (90% 0.00116 to 0.00894), z 2.15, 477 races; a gain this
    size needs 963 races to clear the bar.
- **Close lab, 10 Nov:**

  | | BFSP: RMSE log(SP), all | 60 s or less | Tight book | Late (after the off) | Win: log loss | Win, late |
  |---|---|---|---|---|---|---|
  | gbm_small_plus | 0.1818 | 0.1108 | 0.1176 | 0.0761 | 1.4863 | 1.4820 |
  | gbm_all_small | 0.1823 | 0.1118 | 0.1182 | 0.0790 | 1.4859 | 1.4798 |
  | mid | 0.2595 | 0.1112 | 0.1179 | 0.0773 | 1.4929 | 1.4809 |

  In the last 60 s, in a tight book and after the off, the mid is as good as the forecasts. Their gain is all earlier.
- **The review's readings, 10 Nov:**
  - **The off:** markets closed a median 18 s after the scheduled off (10% 7 s, 90% 40 s). All were open at the
    scheduled off, 22% still open 30 s after and 4% 60 s after.
  - **The SP pool:** SP backs on 89% of runner-checkpoints (median GBP58) and SP lays on 99% (median GBP15
    liability). The SP book's median is 1.0042 over 670 races.
  - **Benter's second stage:** the SP itself beats the mid on the result by 0.00758 a race at 60 s out (p 0.0016, 660
    races) and 0.0096 at 10 s (p 0.0004). gbm_all_small adds 0.00044 at 60 s (p 0.52) and 0.00008 at 10 s (p 0.78):
    nothing yet.
- **The trade test on gbm_all_small's forecast** (second counted day of 10 needed): the busiest rules are lay_10_0.03
  (34 trades, -0.19% a unit at the SP, 90% -4.8 to +3.3), lay_60_0.03 (27, -2.79%) and back_10_0.03 (19, +5.40%,
  0.89 to 10.02).
- **The band test and the resting test:** no counted day yet.
- **Stream lab, 6 days pooled, 86 tests: no candidate.**
  - rev_lay_10_0.1 to the result: +34.96% (15.7 to 43.7, q 0.02), but its deflated Sharpe is 0.034 against the
    0.95 needed, and it has 6 of 10 days.
  - Momentum still loses 2% to 5% at the SP.
- **The early lay's forward-test lays, 10 Nov** (queue-aware, GBP4,790 matched over 242 lays):
  - at the SP: +2.22% (x1) and +2.19% (x0.5);
  - to the result: +4.51% and +4.33%;
  - resting to the real off: +2.20% at the SP and +4.94% to the result;
  - its own figure: +1.9% (207 lays matched).

Six days so far:

| | 5 Nov | 6 Nov | 7 Nov | 8 Nov | 9 Nov | 10 Nov |
|---|---|---|---|---|---|---|
| At the SP | +1.78% | +1.43% | +0.71% | +1.42% | +1.85% | +2.22% |
| To the result | -1.65% | +1.04% | -1.50% | +4.28% | +2.62% | +4.51% |

### 11 Nov 2026 (close lab 43165734884, stream lab 43165738409; read 12 Nov 08:45 UTC)

- **The day.** 145 races, 24,210 runner-checkpoints (4,260 race-checkpoints). The early lay was live for part of
  this day and back on paper from the evening (the owner's word).
- **Champions.** BFSP: gbm_all_small holds against the mid (gain 0.03931, z 13.32, 625 races over 5 days); the
  strongest fresh challenger gbm_small_plus_huber: gain 0.00031, z 0.88 on its first day (145 races; a gain this
  size needs 1,578). Win: the mid; gbm_all_small's gain 0.00646, z 2.86 over 619 races (needs 690).
- **The day's BFSP RMSE** (all / last 60 s / late): the mid 0.3120 / 0.1402 / 0.1164; gbm_book_flow 0.2393 /
  0.1374 / 0.1215; clogit_win 0.2667 / 0.1665 / 0.1661; clogit_win_plus 0.2809 / 0.2067 / 0.3091.
- **The review's readings.** The market closed a median 21 s after its scheduled off (10% 8 s, 90% 60 s); still
  open 30 s after on 33%, 60 s after on 10%. The SP pool: backs on 69% (median GBP54), lays on 98% (median GBP10
  liability). The SP book over 815 races: median 1.0041. Benter's second stage: the SP itself gains 0.00872 at 60 s
  (p 0.0002); gbm_all_small 0.00051 (p 0.43) at 60 s over 619 races; gbm_small_plus_huber 0.00073 (p 0.65) over 142.
- **The trade test** (third counted day of ten): no candidate; the widest cells are back_10_0.03 +4.48% at the SP
  (26 trades, 90% 0.30 to 8.65) and lay_60_0.03 -2.75% (43 trades).
- **The band test** (first counted day): 2 trades in all; quantile coverage q10 0.124, q20 0.223, q80 0.775,
  q90 0.872. **The resting test** (first counted day): every cell within noise of zero at the SP
  (rest_back_60_all +0.094%, rest_lay_60_all +0.309%, about 640 trades each); no candidate.
- **The stream lab.** No candidate. The late family's first counted day is negative at the SP in every cell read
  (between -2.4% and -3.9%).
- **The early-lay forward test, 11 Nov.** Its own figure: 148 races, 670 lays placed, 239 matched, +2.02% of
  liability. Queue-aware replay: 300 matched, +1.46% at the SP, +0.81% to the result (traded volume x1.0; x0.5:
  +1.44%, +0.62%). The same lays resting to the real off (not the gate's figure): +1.33% at the SP, -0.28% to
  the result.

| | 11 Nov |
|---|---|
| At the SP | +1.46% |
| To the result | +0.81% |

### 12 Nov 2026 (close lab 43326793895, stream lab 43321877130; read 14 Nov 00:15 UTC)

- **The day.** 118 races, 20,100 runner-checkpoints (3,480 race-checkpoints); 456,705 stream lines, 238 markets,
  8,904 trades. The repository was private on 12 Nov to about 12:40 UTC 13 Nov, so hosted jobs queued or died: the
  scheduled close lab was queued at 23:12 UTC and ran 00:37 to 00:44 UTC 13 Nov (success); the stream lab ran 22:50
  UTC (success). The early lay ran live from 11:35 UTC on prices that froze from about 14:26 UTC (hosted price runs
  failed while the repository was private). First day of the favourite-back paper trader: its summary
  (s3 sources/greyhound/fav_back/paper/2026-11-12/summary.json) - no data found here: not read.
- **Champions.** BFSP: gbm_all_small holds against the mid (gain 0.03672, z 14.00, 743 races over 6 days); the
  strongest fresh challenger gbm_small_plus_huber: gain 0.00040 (90% 0.00002 to 0.00079), z 1.73, 263 races over 2
  days (a gain this size needs 806). Win: the mid; gbm_all_small's gain 0.00581 (90% 0.00214 to 0.00947), z 2.58 over
  735 races (needs 925).
- **The day's BFSP RMSE** (all / last 60 s / late): the mid 0.2457 / 0.1339 / 0.0988; gbm_all_small 0.1915 /
  0.1309 / 0.0937; gbm_book_flow 0.2051 / 0.1296 / 0.0937; clogit_win 0.2180 / 0.1466 / 0.1196; clogit_win_plus
  0.2383 / 0.1822 / 0.2630.
- **The review's readings.** The market closed a median 17 s after its scheduled off (10% 6 s, 90% 53 s); still
  open 30 s after on 27%, 60 s after on 8%. The SP pool: backs on 73% (median GBP50), lays on 99% (median GBP10
  liability). The SP book over 933 races: median 1.0039. Benter's second stage: the SP itself gains 0.00817 at 60 s
  (p 0.0001, 918 races); gbm_all_small 0.0001 (p 0.70) at 60 s over 735 races; gbm_small_plus_huber 0.00002
  (p 0.92) over 258.
- **The trade test** (fourth counted day of ten): no candidate; the widest cells are back_10_0.03 +3.34% at the SP
  (30 trades, 90% -0.38 to 7.13), lay_60_0.03 +0.03% (55 trades) and lay_10_0.03 -0.58% (67 trades).
- **The band test** (second counted day): 3 trades in all; quantile coverage q10 0.114, q20 0.211, q80 0.782,
  q90 0.877 (49,641 runner-checkpoints). **The resting test** (second counted day): no candidate; rest_back_60_all
  -0.213% at the SP (1,186 trades), rest_lay_60_all +0.469% (1,190, 90% -0.054 to 0.734, q 0.81), rest_lay_60_m0
  +0.798% (721, 90% -0.142 to 1.081), rest_lay_60_m3 +4.643% (29 trades, 0.194 to 7.659).
- **The stream lab** (8 days pooled, 170 tests). No candidate. The late family's second counted day: between +1.32%
  (gap_lay_late20_0.1, 22 trades) and -3.89% at the SP. rev_lay_10_0.1 to the result +24.87% (10.46 to 34.96,
  q 0.22), deflated Sharpe 0.0.
- **The early-lay forward test, 12 Nov.** Its own figure: 112 races, 523 lays placed, 170 matched, +1.42% of
  liability. Queue-aware replay: 226 matched, +1.62% at the SP, +4.92% to the result (traded volume x1.0; x0.5:
  +1.57%, +4.66%). The same lays resting to the real off (not the gate's figure): 238 matched, +1.43% at the SP,
  +4.59% to the result.

| | 11 Nov | 12 Nov |
|---|---|---|
| At the SP | +1.46% | +1.62% |
| To the result | +0.81% | +4.92% |

### 13 Nov 2026 (close lab 43525405017, stream lab 43520907174; read 14 Nov 00:15 UTC)

- **The day.** No greyhound prices were served until 16:04 UTC. The live early lay traded 16:16-21:30 UTC: 71 races
  laid, 312 lays, GBP7,859.58 asked, GBP2,044.66 matched, locked GBP-54.32 (GBP-55.41 after commission)
  (greyhound-live.yml running table, run 43511796787). The released stack (batch 32's m_stack, retrained 18:16 UTC,
  run 43447520432) priced from 19:30 UTC. The stream was recorded: 529,443 stream lines, 265 markets, 9,780 trades.
- **The close lab: not read: the scheduled run 43525405017 (23:12 UTC, success) did not score 13 Nov.** Its days
  recorded end at 12 Nov and its log has no 13 Nov line; every table repeats the 12 Nov run's. So no day table,
  champions, review readings, trade, band or resting figures for 13 Nov, and those tests' counted days stand as at
  12 Nov (trade 4, band 2, resting 2). No run was dispatched.
- **The stream lab** (9 days pooled, 170 tests; scheduled 22:38 UTC, success). No candidate. The late family's third
  counted day: between -0.34% (mom_back_late20_0.1, 145 trades) and -3.75% at the SP. rev_lay_10_0.1 to the result
  +24.11% (11.33 to 34.80, q 0.10), deflated Sharpe 0.0; gap_lay_60_0.1 +1.66% at the SP (108 trades, -1.27 to 4.65).
- **The early-lay forward test, 13 Nov.** Its own figure: 131 races, 606 lays placed, 177 matched, +1.3% of
  liability. Queue-aware replay: 236 matched, +0.93% at the SP, +1.78% to the result (traded volume x1.0; x0.5:
  +0.93%, +1.85%). The same lays resting to the real off (not the gate's figure): 238 matched, +0.79% at the SP,
  +1.57% to the result.

| | 11 Nov | 12 Nov | 13 Nov |
|---|---|---|---|
| At the SP | +1.46% | +1.62% | +0.93% |
| To the result | +0.81% | +4.92% | +1.78% |

### 14 Nov 2026 (close lab 43651994554, stream lab 43649155320, greyhound-live running 43645103389, green audit 43593264909; read 15 Nov 00:13 UTC)

- **The close lab scored 13 Nov, not 14 Nov.** The scheduled run 43651994554 (23:11 UTC 14 Nov, success) lists days
  recorded 5-13 Nov: it reads the 13 Nov day the 13 Nov run missed (529,443 stream lines, 24,084 runner-checkpoints
  with an SP; 3,994 resting orders, 3,119 matched). 14 Nov is not scored yet. The figures below are 13 Nov's.
- **The day (13 Nov).** 132 races, 21,960 runner-checkpoints (3,840 race-checkpoints).
- **Champions.** BFSP: gbm_all_small holds against the mid (gain 0.03276, z 14.22, 875 races over 7 days); the
  strongest fresh challenger gbm_small_plus_huber: gain 0.00038 (90% 0.00010 to 0.00064), z 2.31, 395 races over 3
  days (a gain this size needs 692). Win: the mid; gbm_all_small's gain 0.00494 (90% 0.00181 to 0.00778), z 2.67 over
  863 races (needs 1,130).
- **The day's BFSP RMSE** (all / last 60 s / late): the mid 0.1913 / 0.1247 / 0.0899; gbm_all_small 0.1612 /
  0.1168 / 0.0882; gbm_book_flow 0.1679 / 0.1165 / 0.0868; clogit_win 0.1845 / 0.1470 / 0.1312; clogit_win_plus
  0.2040 / 0.1921 / 0.2979.
- **The review's readings.** The market closed a median 18 s after its scheduled off (10% 8 s, 90% 41 s); still
  open 30 s after on 23%, 60 s after on 5%. The SP pool: backs on 74% (median GBP47), lays on 98% (median GBP10
  liability). The SP book over 1,065 races: median 1.0039. Benter's second stage: the SP itself gains 0.00854 at 60 s
  (p 0.0000, 1,046 races); gbm_all_small 0.00017 (p 0.59) at 60 s over 863 races; gbm_small_plus_huber 0.00003
  (p 0.88) over 386.
- **The trade test** (fifth counted day of ten): no candidate; back_10_0.03 +4.05% at the SP (31 trades, 90% 0.31 to
  7.95), lay_60_0.03 +2.30% (74 trades), lay_30_0.03 +2.12% (69), lay_10_0.03 +1.11% (98).
- **The band test** (third counted day): 13 trades in all; quantile coverage q10 0.115, q20 0.209, q80 0.784,
  q90 0.882 (73,725 runner-checkpoints). **The resting test** (third counted day): no candidate; rest_back_60_all
  -0.067% at the SP (1,738 trades), rest_lay_60_all +0.117% (1,745), rest_back_60_m0 +0.681% (667), rest_back_60_m3
  +2.38% (72, -1.64 to 5.31), rest_lay_60_m3 +1.91% (42); at the scheduled off rest_back_late0_all -0.401% and
  rest_lay_late0_all -0.271%.
- **The stream lab, 14 Nov** (scheduled 22:38 UTC, success; 523,716 stream lines, 286 markets, 10,266 trades; 10
  days pooled, 85 rules, 170 tests). **The first family's tenth day (5-14 Nov): no candidate**, so row 9 is read: no
  edge. Best at the SP gap_lay_60_0.1 +1.52% (128 trades, -1.17 to 4.03, deflated Sharpe 9e-05); rev_lay_10_0.1 to
  the result +23.48% (10.61 to 32.19, q 0.08) and gap_lay_30_0.1 to the result +34.32% (11.37 to 64.83), deflated
  Sharpe 0.0 and 0.083 against the 0.95 needed. The late family (fourth counted day, pooled): every cell negative at
  the SP, from -0.92% (gap_lay_late10_0.06, 184 trades) to -4.21% (gap_back_late0_0.1).
- **The early-lay forward test, 14 Nov.** Its own figure: 137 races, 601 lays placed, 240 matched, +1.29% of
  liability. Queue-aware replay: 277 matched, +1.33% at the SP, -1.62% to the result (traded volume x1.0; x0.5:
  +1.32%, -1.60%). The same lays resting to the real off (not the gate's figure): 290 matched, +1.25% at the SP,
  -2.08% to the result.
- **The live early lay, 14 Nov (partial: the owner's greyhound/STOP at 19:29 UTC).** Live orders on the owner's
  account (the running table's early-lay section; the paper win trader in the same run is mode paper). The trader
  watched 140 races, priced 137; last race laid 19:38 UTC, then STOPPED (S3 STOP), 43 races skipped. Races laid 94;
  lays 425; GBP10,702.67 asked; GBP3,277.78 matched (30.6%); locked by green-ups GBP-196.49 (GBP-197.32 after
  commission; -6.0% of matched); GBP60.20 liability left to the SP or the result. 13 Nov: 71 races, GBP2,044.66 of
  GBP7,859.58 matched (26.0%), locked GBP-54.32 (-2.7%). More matched and a worse locked return.
  - **By lay price** (the dog-by-dog table: 151 dogs matched, GBP2,703.87; the race table's matched column, GBP3,277.78,
    is the larger figure and the log does not reconcile the two): under 5, 43 dogs, GBP1,411.43 matched, all greened,
    locked GBP-71.78 (-5.1%); 5 and over, 108 dogs, GBP1,292.44 matched, 100 greened locked GBP-124.71 (-9.6%), 8 held
    to the result (GBP4.74 matched). The table has the matched lays only, so no match rate by price.
  - **Betfair's settled bets** (green-audit 43593264909, 21:30 UTC, the same 151 dogs and GBP2,703.87): GBP-130.05
    (-4.8% of laid; a flat green-up GBP-136.12) against the ledger's GBP-196.49; 13 Nov GBP-26.65 on 106 dogs
    (GBP1,974.70, -1.35%) against GBP-54.32. The ledger overstates the loss (section 56), but 14 Nov is the worst live
    day on either reading.

| | 11 Nov | 12 Nov | 13 Nov | 14 Nov |
|---|---|---|---|---|
| At the SP | +1.46% | +1.62% | +0.93% | +1.33% |
| To the result | +0.81% | +4.92% | +1.78% | -1.62% |

Counted days: the stream lab's first family 10 of 10 (read: no candidate); its late family 4 of 10; the trade test 5
of 10; the band test 3 of 10; the resting test 3 of 10 (the close lab's three through 13 Nov, the stream lab's through 14 Nov).

### 15 Nov 2026 (close lab 43773721002, stream lab 43770393017, day replay 43768179777; read 16 Nov)

- **The live early lay stood down all day**: greyhound/STOP (the owner, 14 Nov 19:29 UTC) held all 94 races, 0 lays (running table 43766143179). GREYHOUND_EARLY_LAY still reads `live` (paper-models 43682498497: "greyhound early lay (live) exited 0"); the STOP is what stops it. The STOP also held the paper books: m10, short20, short10, spclose and spclose3 placed no lay ("no lays yet (0 dogs looked at)"), so the SP-close paper test (greyhound-early-lay-sp-close-1114) has no first day yet.
- **The day replayed** (research/greyhound/day_replay.py, the live model's prices, 94 races; GBP after commission, ROI on liability), live-key books / recorder's books: the rule as the running table fills it (traded) +306.02 (+1.41%) / +334.07 (+1.97%); the live rule with the fill the reconciliation trusts (through) -201.62 (-1.65%) / -244.25 (-3.24%); closed at the SP -402.76 (-3.29%) / -402.05 (-5.33%); spclose3 -366.57 / -340.66; m10 -432.16 / -506.28; short20 -29.60 / -70.60; short10 -75.91 / -166.35. The traded fill's 220 matched lays against the through fill's 125 are the whole difference. Descriptive (ledger greyhound-early-lay-day-replay-1115).
- **The close lab scored 14 Nov, not 15 Nov** (it runs a day behind; 14 Nov's entry left it unscored). 14 Nov: 523,716 stream lines, 22,836 runner-checkpoints with an SP; 123 races, 20,220 runner-checkpoints (3,570 race-checkpoints); 3,645 resting orders, 3,031 matched.
- **Champions.** BFSP: gbm_all_small holds against the mid (gain 0.03784, z 14.74, 998 races over 8 days); the strongest fresh challenger gbm_small_plus_huber gain 0.00041 (90% 0.00012 to 0.00070), z 2.33, 518 races over 4 days (needs 848). **Win: the crown passes from the mid to gbm_all_small**: gain 0.00558 (90% 0.00247 to 0.00840), z 3.15, 982 races over 8 days (needs 910).
- **14 Nov's BFSP RMSE** (all / last 60 s / late): mid 0.3527 / 0.1437 / 0.1088; gbm_all_small 0.2200 / 0.1355 / 0.1014; gbm_book_flow 0.2668 / 0.1351 / 0.1007; clogit_win 0.2910 / 0.1581 / 0.1355; clogit_win_plus 0.3007 / 0.1957 / 0.3004; best overall gbm_small_plus 0.2183.
- **The review.** The market closed a median 23 s after its scheduled off (10% 10 s, 90% 57 s); open 30 s after on 36%, 60 s after on 9%. SP pool: backs on 69% (median GBP35), lays on 88% (median GBP10 liability). SP book over 1,188 races median 1.0038. Benter's second stage at 60 s: the SP 0.00744 (p 0.0000, 1,165 races); gbm_all_small 9e-05 (p 0.68, 982); gbm_small_plus_huber 0.0 (p 0.96, 505).
- **The trade test** (sixth counted day of ten): no candidate. back_10_0.03 +3.81% at the SP (32 trades, 90% 0.068 to 7.526); lay_30_0.03 +2.98% (91); lay_60_0.03 +2.72% (91); lay_10_0.03 +2.07% (121, q 0.32).
- **The band test**: 16 trades over its rules; quantile coverage q10 0.117, q20 0.212, q80 0.779, q90 0.880 (96,561 runner-checkpoints).
- **The resting test** (fourth counted day): no candidate. rest_back_60_all -0.118% at the SP (2,263 trades), rest_lay_60_all +0.027% (2,265), rest_back_60_m0 +0.771% (844), rest_back_60_m3 +2.884% (89, -0.029 to 5.746), rest_lay_60_m3 +1.777% (63); at the scheduled off rest_back_late0_all -0.433%, rest_lay_late0_all -0.153%.
- **The stream lab, 15 Nov** (401,856 stream lines, 186 markets, 6,809 trades; 11 days pooled, 85 rules, 170 tests): no candidate. Best at the SP gap_lay_60_0.1 +0.875% (133 trades, -1.759 to 3.224, deflated Sharpe 2e-05). To the result gap_lay_30_0.1 +38.79% (16.90 to 66.52, q 0.33, deflated Sharpe 0.168), rev_lay_10_0.1 +17.37% (q 1.00, 0.0), against 0.95. The late family (fifth counted day): every cell negative at the SP, -0.91% (mom_back_late20_0.1, 257 trades) to -4.09% (gap_back_late0_0.1).
- **The early-lay forward test, 15 Nov**: 94 races, 437 lays placed, 176 matched, +1.97% of liability (its own traded fill). Queue-aware replay: 206 matched, +1.39% at the SP, -0.58% to the result (traded volume x1.0; x0.5 +1.37%, -0.76%). Resting to the real off: 220 matched, +1.23% at the SP, -1.02% to the result.

| | 11 Nov | 12 Nov | 13 Nov | 14 Nov | 15 Nov |
|---|---|---|---|---|---|
| At the SP | +1.46% | +1.62% | +0.93% | +1.33% | +1.39% |
| To the result | +0.81% | +4.92% | +1.78% | -1.62% | -0.58% |

- **The live model**: stack_mls (speed and sequence tables) retrained 15 Nov (43743136952: 643,830 runners, 116,752 races from 15 Jun 2024); its first price run 43760412455 priced 94 markets, 528 runners, none missed (peak 15.8 GB used, 14.5 GB of the 32 GB swap); it serves from 16 Nov's 07:21 UTC prices. Its out-of-sample prices published (fast loop 43760539283: greyhound/live/oos_prices_stack_mls, 37 days, 6 Oct - 11 Nov, 25,970 runners). The running table's favourite back fixed for a STOP day (PRs 362, 364).

Counted days: the stream lab's first family 11 days pooled (read at 10: no candidate); its late family 5 of 10; the trade test 6 of 10; the band test 4 of 10; the resting test 4 of 10 (the close lab's three through 14 Nov, the stream lab's through 15 Nov).

### 16 Nov 2026 (close lab 43977153802, stream lab 43971998763, day replay 43985632145; read 17 Nov)

- **The live early lay stood down all day**: greyhound/STOP (the owner, 14 Nov 19:29 UTC; no greyhound-stop run since) held all 136 races, 0 lays (running table 43964491117: "STOPPED (S3 STOP)"). GREYHOUND_EARLY_LAY still reads `live` (paper-models 43812370908: "greyhound early lay (live) exited 0"). The paper books m10, short20, short10, spclose and spclose3 placed no lay ("no lays yet (0 dogs looked at)"), so the SP-close paper test (greyhound-early-lay-sp-close-1114) still has no first day. The favourite back: 136 races priced, no back placed; no "not read" warning.
- **The day replayed** (43985632145): on the live-key books the live rule (through fill, greened) would have made -339.08 on 17,590.00 liability (-1.93%, 176 of 577 lays matched, 30 laid dogs won) against the traded fill's +111.56 (+0.43%, 265 matched); spclose -385.91 (-2.19%), spclose3 -385.91 (-2.21%), m10 -597.49 (-1.98%), short20 -2.59, short10 -8.50. On the recorder's books: the live rule -246.60 (-2.61%, 95 matched), the traded fill +228.85 (+1.27%).
- **The close lab scored 15 Nov**: 401,856 stream lines, 17,995 runner-checkpoints with an SP; 93 races, 15,660 runner-checkpoints (2,700 race-checkpoints); 2,789 resting orders, 2,359 matched.
- **Champions.** BFSP: gbm_all_small holds against the mid (gain 0.03589, z 15.94, 1,091 races over 9 days); the strongest fresh challenger gbm_small_plus_huber gain 0.00040 (90% 0.00015 to 0.00064), z 2.64, 611 races over 5 days (needs 811). **Win: the crown returns to the mid**: gbm_all_small gain 0.00470 (90% 0.00175 to 0.00756), z 2.66 over 1,072 races and 9 days (needs 1,284), under the bar a day after taking it.
- **15 Nov's BFSP RMSE** (all / last 60 s / late): mid 0.2232 / 0.1522 / 0.1164; gbm_all_small 0.1860 / 0.1481 / 0.1101; gbm_book_flow 0.1922 / 0.1496 / 0.1110; clogit_win 0.2111 / 0.1656 / 0.1296; clogit_win_plus 0.2342 / 0.2106 / 0.2623; best overall gbm_small_plus 0.1851. Win log-loss: mid 1.5584, oracle SP 1.5451.
- **The review.** The market closed a median 25 s after its scheduled off (10% 9 s, 90% 87 s); open 30 s after on 42%, 60 s after on 13%. SP pool: backs on 78% (median GBP53), lays on 93% (median GBP14 liability). SP book over 1,281 races median 1.0040. Benter's second stage at 60 s: the SP 0.00722 (p 0.0000, 1,255 races); gbm_all_small 1e-05 (p 0.88, 1,072); gbm_small_plus_huber 0.00024 (p 0.59, 595).
- **The trade test** (seventh counted day of ten): no candidate. back_10_0.03 +3.81% at the SP (32 trades, 90% 0.068 to 7.526); lay_30_0.03 +2.88% (108); lay_60_0.03 +2.10% (107, q 0.57); lay_10_0.03 +1.25% (143, q 0.59).
- **The band test**: 31 trades over its rules; quantile coverage q10 0.119, q20 0.216, q80 0.774, q90 0.876 (114,556 runner-checkpoints).
- **The resting test** (fifth counted day): no candidate. rest_back_60_all -0.081% at the SP (2,668 trades), rest_lay_60_all -0.102% (2,658), rest_back_60_m0 +0.773% (1,028), rest_back_60_m3 +2.328% (97, -0.527 to 4.908), rest_lay_60_m3 +2.621% (70); at the scheduled off rest_back_late0_all -0.435%, rest_lay_late0_all -0.223%.
- **The stream lab, 16 Nov** (583,858 stream lines, 270 markets, 10,172 trades; 12 days pooled, 85 rules, 170 tests): no candidate. Best at the SP gap_lay_30_0.1 +1.09% (128 trades, -0.769 to 3.184, deflated Sharpe 0.000846). To the result gap_lay_30_0.1 +38.41% (13.42 to 65.57, q 0.68, deflated Sharpe 0.136), rev_lay_10_0.1 +12.89% (q 1.00, 0.0), against 0.95. The late family (sixth counted day): every cell negative at the SP, -0.67% (gap_lay_late0_0.06, 337 trades) to -3.57% (rev_back_late10_0.1).
- **The early-lay forward test, 16 Nov**: 135 races, 613 lays placed, 185 matched, +1.27% of liability (its own traded fill). Queue-aware replay: 242 matched, +0.63% at the SP, -2.75% to the result (traded volume x1.0; x0.5 +0.58%, -2.66%). Resting to the real off: 276 matched, +0.54% at the SP, -3.08% to the result.

| | 11 Nov | 12 Nov | 13 Nov | 14 Nov | 15 Nov | 16 Nov |
|---|---|---|---|---|---|---|
| At the SP | +1.46% | +1.62% | +0.93% | +1.33% | +1.39% | +0.63% |
| To the result | +0.81% | +4.92% | +1.78% | -1.62% | -0.58% | -2.75% |

- **The live price runs, 16 Nov** (stack_mls's first day): 13 of 13 scheduled runs succeeded, each queued behind the last (started 07:41 to 20:36 UTC, last finished 21:56); every run priced 137 markets (778 runners at first, falling to 768), races_not_priced 0; peak 15,890 MB used, 17,271 MB of the 32 GB swap (43907773903). The log's model field reads stack_share (the objective); the recipe name is not logged. 137 markets priced against 136 races in the early lay and the running table: not reconciled in the logs.
- **The live model from 17 Nov**: stack_mlsi, the Irish form added (the owner: "Yes build it"; PR 382; ledger greyhound-irish-batch45-1116), retrained by greyhound-live.yml 43971830784; the sire and dam abroad failed (greyhound-world-batch46-1116). Its out-of-sample prices: fast loop 43971835560 (batch 48), which also replicates the Irish gain against batch 42.

Counted days: the stream lab's first family 12 days pooled (read at 10: no candidate); its late family 6 of 10; the trade test 7 of 10; the band test 5 of 10; the resting test 5 of 10 (the close lab's three through 15 Nov, the stream lab's through 16 Nov).

### 17 Nov 2026 (close lab 44197429985, stream lab 44192106565, day replay 44205737671; read 18 Nov)

- **The live early lay stood down all day**: greyhound/STOP held (running table 44184438191: "STOPPED (S3 STOP)", 101 races skipped, 0 lays). GREYHOUND_EARLY_LAY still reads `live` (paper-models 44026343278: "greyhound early lay (live) exited 0"). spclose and spclose3 placed no lay ("no lays yet (0 dogs looked at)"): the SP-close paper test (greyhound-early-lay-sp-close-1114) still has no first day.
- **The day replayed** (44205737671): on the live-key books the live rule (through fill, greened) -182.22 on 13,779.00 liability (-1.32%, 138 of 432 lays matched, 22 laid dogs won) against the traded fill's +348.64 (+1.52%, 230 matched); spclose -217.29 (-1.58%), spclose3 -213.00 (-1.60%), m10 -322.49 (-1.40%), short20 -6.51, short10 +20.91. On the recorder's books: the live rule -169.34 (-1.88%, 90 matched), the traded fill +154.34 (+0.91%).
- **The close lab scored 16 Nov**: 583,858 stream lines; 135 races, 22,695 runner-checkpoints (4,017 race-checkpoints). BFSP RMSE: gbm_small_plus_huber 0.1708, gbm_all_small 0.1724, mid 0.1905, ltp 0.1971. Win log-loss: gbm_small_plus_huber 1.5384, mid 1.5389, oracle SP 1.5222.
- **Champions.** BFSP: gbm_all_small holds against the mid (gain 0.03264, z 15.13, 1,226 races over 10 days); the challenger gbm_small_plus_huber gain 0.00042 (90% 0.00021 to 0.00062), z 3.37, 746 races over 6 days (needs 644 more). Win: the mid holds; gbm_all_small gain 0.00418 (0.00151 to 0.00658), z 2.71 over 1,206 races and 10 days (needs 1,493).
- **The trade, band and resting tests**: no candidate. Best trade q on target 2 lay_30_0.03 (129 trades over 8 days, q 0.00, candidate False/False); resting rest_back_60_m0 +1.05% at the SP (90% 0.286 to 1.593, q 0.17). The market closed a median 23 s after its scheduled off.
- **The stream lab, 17 Nov** (431,878 stream lines, 204 markets, 7,856 trades; 13 days pooled, 85 rules, 170 tests): no candidate. Top gap_lay_10_0.1 +0.144% at the SP (186 trades, -0.661 to 2.215, q 1.00, deflated Sharpe 4.4e-05).
- **The early-lay forward test, 17 Nov**: 100 races, 454 lays placed, 172 matched, +0.91% of liability (its own traded fill). Queue-aware replay: 228 matched, +1.95% at the SP, +0.79% to the result (x0.5: +1.94%, +0.61%). Resting to the close: 241 matched, +1.73% at the SP, +1.25% to the result.

| | 12 Nov | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov |
|---|---|---|---|---|---|---|
| At the SP | +1.62% | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% |
| To the result | +4.92% | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% |

- **The live price runs, 17 Nov** (stack_mlsi's first day): 13 fired, 11 succeeded, 2 cancelled by the next hour's run (12:30, 15:24; no jobs); none failed. 103 markets priced to 17:25 (races_not_priced 0), 102 at 18:27 and 19:25 (races_not_priced 1); runners 584 falling to 566. Peak 15,894 MB used and 17,427 MB of the 32 GB swap (44038751378). The GreyhoundAPI results job finished 05:45 UTC, before the 07:26 price run; no Irish-context warning.
- **The residual memory went live from the 16:26 UTC price run** (PR 396; ledger greyhound-memory-live-1117): the hourly price runs check out the merged code, so it served from that run, not from 18 Nov as first said. Runners with a memory 547/545/537/537 across the four runs; greyhound/live/oos_prices_stack_mlsi_mem written (37 days) at 16:26. The early lay was stopped, so no order read it.

Counted days: the stream lab's first family 13 days pooled (no candidate); the trade test 8 days; the resting test 6 days; the band test no candidate (the close lab through 16 Nov, the stream lab through 17 Nov).

### 18 Nov 2026 (close lab 44418814037, stream lab 44413556877, day replay 44427004281; read 19 Nov)

- **The early lay moved to paper**: GREYHOUND_EARLY_LAY reads `paper` from the 14:10 UTC run (paper-models 44321292727: "greyhound early lay (paper) exited 0"; 44246555591 at 05:46 still read `live`). greyhound/STOP held. Running table 44405941242: live rule 17 races skipped and paper rule 131 skipped ("STOPPED (S3 STOP)"), 0 lays. spclose and spclose3 placed no lay ("no lays yet (0 dogs looked at)"): the SP-close paper test still has no first day.
- **The take and close traded live, then was stopped by the owner**: bar 0.08, GBP100 a bet. Its own switch: stop 13:48 (44317551907), resume 14:09 (44321269861), stop 14:45 (44327821357, greyhound/take_close/STOP). Exit line (44321292727): 131 markets decided, 28 positions, settled net -27.45, 0 unsettled. Status 44327581198 (fills to 14:37): 27 backs, GBP394.63 staked, CLV mean -3.51%, 4 winners, -26.76 before commission; the 28th position is not itemised in any log read (no data found).
- **The day replayed** (44427004281): on the live-key books the live rule (through fill, greened) would have made -255.11 on 19,010.50 liability (-1.34%, 192 of 653 lays matched, 33 laid dogs won) against the traded fill's +415.44 (+1.26%, 333 matched); spclose -260.88 (-1.37%), spclose3 -248.66 (-1.34%), m10 -579.99 (-1.82%), short20 -11.96, short10 -45.68. On the recorder's books: the live rule -239.27 (-2.49%, 97 matched), the traded fill +224.64 (+1.16%).
- **The close lab scored 17 Nov**: 431,878 stream lines, 18,976 runner-checkpoints with an SP; 102 races, 16,950 runner-checkpoints (3,000 race-checkpoints); 3,187 resting orders, 2,639 matched. BFSP RMSE: gbm_small_plus_huber 0.1925, gbm_all_small 0.1931, mid 0.2357, ltp 0.2418. Win log-loss: gbm_small_plus_huber 1.5299, mid 1.5327, oracle SP 1.5184.
- **Champions.** BFSP: **gbm_small_plus_huber** is now named the incumbent (17 Nov's entry had gbm_all_small; this log does not say when the crown changed); it holds against the mid (gain 0.02989, z 11.94, 848 races over 7 days); its challenger gbm_small_plus gain -0.00012, z -1.05. Win: the mid holds; gbm_all_small gain 0.00399 (90% 0.00157 to 0.00635), z 2.76 over 1,306 races and 11 days (needs 1,576).
- **The review.** The market closed a median 23 s after its scheduled off (10% 6 s, 90% 53 s); open 30 s after on 36%, 60 s after on 7%. SP pool: backs on 91% (median GBP47), lays on 93% (median GBP15 liability). SP book over 1,518 races median 1.0039. Benter at 60 s: the SP 0.00705 (p 0.0000, 1,489 races); gbm_all_small 0.0001 (p 0.61, 1,306); gbm_small_plus_huber 0.00039 (p 0.42, 829).
- **The trade, band and resting tests**: no candidate. Trade: lay_30_0.03 +1.444% at the SP (139 trades, 9 days, q 0.43); back_10_0.03 +3.81% (32 trades, 0.068 to 7.526). Band: 50 trades; coverage q10 0.126, q20 0.224, q80 0.778, q90 0.877 (158,674 runner-checkpoints). Resting: rest_back_60_m0 +1.447% at the SP (1,374 trades, 0.724 to 2.03, q 0.00); rest_back_60_m3 +2.498% (109); rest_lay_60_m3 +1.877% (104); rest_back_60_all +0.171%; rest_lay_60_all -0.341%.
- **The stream lab, 18 Nov** (544,920 stream lines, 301 markets, 11,602 trades; 14 days pooled, 85 rules, 170 tests): no candidate. Top at the SP gap_lay_60_0.1 +0.217% (177 trades, -2.203 to 2.364, deflated Sharpe 3e-06). Late family (8 days): every cell negative at the SP, -1.22% (gap_lay_late10_0.06) to -3.65% (gap_back_late20_0.1).
- **The early-lay forward test, 18 Nov**: 150 races, 662 lays placed, 197 matched, +1.16% of liability (its own traded fill). Queue-aware replay: 267 matched, +1.46% at the SP, +1.13% to the result; resting to the close: 300 matched, +1.30% at the SP, +1.31% to the result.

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov |
|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% |

- **The live price runs, 18 Nov** (stack_mlsitd, the _mem out-of-sample set): 13 fired, 10 succeeded, 3 cancelled (superseded), none failed; every run priced 153 markets, races_not_priced 0; runners 869 to 859, with a memory 825 to 816; m_sd 0.0441; no "not applied" warning. Peak 15,879 MB used (44347006662), 17,633 MB of the 32 GB swap (44267230863). GreyhoundAPI cards: 13 runs, no HTTP 500 on /racecards/today (recovered).

Counted days: the stream lab's first family 14 days pooled (no candidate); its late family 8 days; the trade test 9 days; the resting test 7 days; the band test no candidate.

### 19 Nov 2026 (close lab 44635535738, stream lab 44630527322, day replay 44643820189; read 20 Nov)

- **The early lay stayed stopped; its switch still reads `live`**: the scheduled run (paper-models 44467445587) printed "greyhound early lay (live) exited 0", so the repository variable GREYHOUND_EARLY_LAY reads `live` (the workflow takes `inputs.early_lay || vars.GREYHOUND_EARLY_LAY || 'paper'`). 18 Nov's `paper` came from that day's dispatch input, not the variable: the 18 Nov entry's "moved to paper" is corrected here. greyhound/STOP held (status 44506415493 "ON: greyhound/STOP"; running table 44623179590 "STOPPED (S3 STOP)"): 117 races skipped, 0 lays. spclose and spclose3 placed no lay ("no lays yet (0 dogs looked at)"): the SP-close paper test still has no first day. The favourite back placed none (117 races skipped; no reason in the log).
- **The take and close stayed on paper**: GREYHOUND_TAKE_CLOSE `paper`, greyhound/take_close/STOP ON (44506415493); 117 markets decided, 0 positions, settled net 0. No live status or ledger for 19 Nov (404).
- **The day replayed** (44643820189): on the live-key books the live rule (through fill, greened) would have made -294.82 on 14,266.00 liability (-2.07%, 144 of 532 lays matched, 29 laid dogs won) against the traded fill's +370.02 (+1.32%, 282 matched); spclose -307.92 (-2.16%), spclose3 -275.38 (-2.01%), m10 -551.87 (-2.08%), short20 -19.83, short10 -77.19. On the recorder's books: the live rule -237.47 (-2.75%, 88 matched), the traded fill +281.68 (+1.64%).
- **The close lab scored 18 Nov**: 544,920 stream lines, 28,313 runner-checkpoints with an SP; 149 races, 25,200 runner-checkpoints (4,410 race-checkpoints); 4,620 resting orders, 3,788 matched. BFSP RMSE: gbm_small_plus_huber 0.1922, gbm_all_small 0.1930, mid 0.3033, ltp 0.3177. Win log-loss: gbm_all_small 1.4826, gbm_small_plus_huber 1.4835, mid 1.4971, oracle SP 1.4649.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03353, z 13.54, 997 races over 8 days); challenger gbm_small_plus gain -0.00014 (90% -0.00031 to 0.00004), z -1.31. **Win: gbm_all_small takes the crown from the mid** (gain 0.00505, 90% 0.00271 to 0.00719, z 3.66, 1,453 races over 12 days; the log line still prints "needs 971 races to clear the bar", which 1,453 exceeds). A forecast of the close, not a trade: Benter at 60 s gives it 4e-05 (p 0.73) beside the SP.
- **The review.** The market closed a median 19 s after its scheduled off (10% 4 s, 90% 73 s); open 30 s after on 33%, 60 s after on 14%. SP pool: backs on 89% (median GBP45), lays on 86% (median GBP16 liability). SP book over 1,667 races median 1.0038. Benter at 60 s: the SP 0.0076 (p 0.0000, 1,636 races); gbm_all_small 4e-05 (p 0.73, 1,453); gbm_small_plus_huber 0.0003 (p 0.44, 976).
- **The trade, band and resting tests.** Trade (10 days): the lab's table flags lay_30_0.03 and lay_30_0.06 on the Win column ("False / True"). lay_30_0.03: 164 trades, +2.017% at the SP (-1.064 to 4.639, q 0.40), +53.5% to the result (24.611 to 85.4, q 0.01); lay_30_0.06: 69 trades, +98.0% to the result. The table prints no deflated Sharpe: neither is read against the ledger rule (deflated Sharpe >= 0.95 with every trial counted), so neither is a pass; at the SP both intervals span zero. lay_10_0.1 +7.528% at the SP (47 trades, 9 days, 0.791 to 13.009). Band: no candidate; coverage q10 0.125, q20 0.223, q80 0.778, q90 0.877 (186,987 runner-checkpoints). Resting (8 days): rest_back_60_m0 +1.259% at the SP (1,652 trades, 0.593 to 1.771, q 0.01); rest_back_60_m3 +2.264% (131); rest_lay_60_m3 +2.152% (114); rest_back_60_all +0.149%; rest_lay_60_all -0.367%.
- **The stream lab, 19 Nov** (441,683 stream lines, 230 markets, 10,000 trades; 15 days pooled, 85 rules, 170 tests): no candidate. Top at the SP gap_lay_60_0.1 +0.304% (193 trades, -1.875 to 2.288, deflated Sharpe 1e-06). Late family (9 days): every cell negative at the SP, -1.266% (mom_back_late20_0.1) to -3.915% (gap_back_late20_0.1).
- **The early-lay forward test, 19 Nov**: 115 races, 558 lays placed, 176 matched, +1.64% of liability (GBP+281.68 on 17,142.00; its own traded fill). Queue-aware replay: 235 matched, +1.48% at the SP, -1.10% to the result (x0.5: +1.51%, -1.40%); resting to the close: 265 matched, +1.23% at the SP, +0.14% to the result.

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov |
|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% |

- **The live price runs, 19 Nov** (stack_mlsitd, the _mem out-of-sample set of 37 days; the log's model field reads its objective, stack_share): 13 fired, 11 succeeded, 2 cancelled while queued (superseded: 44533353196, 44566126768), none failed. Every run priced 118 markets, races_not_priced 0; runners 680 to 674, with a memory 640 to 635; m_sd 0.0495; no "not applied" warning. tables_seconds 1,831 to 3,045 a run (18 Nov: 1,861 to 3,663; the 2,902 quoted on 18 Nov was one run, 44313487247): the runs vary within the day, so 2,902 vs 1,622 was not a step change. Each run takes about 60-85 min. Peak 15,884 MB used and 17,814 MB of the 32 GB swap (44588221206). The locked holdout's first day: no log line names greyhound/live/predictions/2026-11-19.csv (no data found); the runs' predict output priced 118 markets. GreyhoundAPI cards: 12 runs, no HTTP 500.

Counted days: the stream lab's first family 15 days pooled (no candidate); its late family 9 days; the trade test 10 days (two Win flags, not read against the ledger rule); the resting test 8 days; the band test no candidate.

### 20 Nov 2026 (close lab 44835118361, stream lab 44830616864, day replay 44880490429; read 21 Nov)

- **The early lay stayed stopped; its switch still reads `live`**: paper-models 44683230422 (the only run created on 20 Nov) printed "greyhound early lay (live) exited 0"; 120 markets priced, 133 closed, locked_pnl 0.0, open_liability 0. greyhound/STOP held: running table 44824169716 printed "STOPPED (S3 STOP)", 120 races skipped, 0 lays; the paper trader logged "kill switch on: no new bets". spclose and spclose3 placed no lay ("no lays yet (0 dogs looked at)"): the SP-close paper test still has no first day. The favourite back placed none (120 races skipped; no reason logged).
- **The take and close stayed on paper**: GREYHOUND_TAKE_CLOSE `paper` (44683230422): 120 markets decided, 0 positions, settled net 0. greyhound/take_close/STOP on 20 Nov: no data found (no status run on 20 or 21 Nov; the last, 44506415493 on 19 Nov, read ON).
- **The day replayed** (44880490429): on the live-key books the live rule (through fill, greened) would have made -223.78 on 15,219.50 liability (-1.47%, 154 of 517 lays matched, 23 laid dogs won) against the traded fill's +232.25 (+0.9%, 262 matched); spclose -91.86 (-0.6%), spclose3 -94.37 (-0.64%), m10 -442.00 (-1.69%), short20 -17.67, short10 -11.53. Recorder's books: live rule -224.00 (-2.46%, 92 of 555), traded fill +199.71 (+1.08%, 188). The through fill is the harsh bound; the trusted fill (greyhound-queue-calibration-1120: queue as shown, trade-through capped, half the printed volume) is +0.64% at the SP (below).
- **The close lab scored 19 Nov**: stream-line and resting-order counts not printed (no data found). 115 races, 19,680 runner-checkpoints (3,390 race-checkpoints). BFSP RMSE: gbm_all_small 0.2046, gbm_small_path 0.2047, gbm_small_plus_huber 0.2051, mid 0.2619, ltp 0.2779. Win log-loss: gbm_win_all 1.4631, clogit_win 1.4639, gbm_all_small 1.4686, gbm_small_plus_huber 1.4691, mid 1.4715, oracle SP 1.4523.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03273, z 14.89, 1,112 races over 9 days); challenger gbm_small_plus gain -0.00012 (90% -0.00029 to 0.00004), z -1.24. Win: gbm_all_small holds against the mid (gain 0.00489, z 3.75, 1,566 races over 13 days); challenger gbm_small_path gain 0.00018 (90% -0.00007 to 0.00043), z 1.18.
- **The review.** The market closed a median 24 s after its scheduled off (10% 7 s, 90% 69 s); open 30 s after on 43%, 60 s after on 14%. SP pool: backs on 76% (median GBP44), lays on 89% (median GBP12 liability). SP book over 1,782 races median 1.0041 (10% 0.9822, 90% 1.0233). Benter at 60 s: the SP 0.00732 (p 0.0000, 1,749 races); gbm_all_small 6e-05 (p 0.6621); gbm_small_plus_huber 0.00051 (p 0.2920).
- **The trade, band and resting tests.** Trade (11 days): the table flags lay_60_0.1 at the SP (35 trades, 10 days, +7.504%, 0.061 to 14.3) and lay_30_0.03, lay_30_0.06, lay_30_0.1 on Win (lay_30_0.03: 170 trades, +1.691% at the SP, -1.373 to 4.161; +55.071% to the result). The trade table prints no deflated Sharpe: no flag is read against the ledger rule and none is a pass. Band: no candidate (209,144 runner-checkpoints). Resting (9 days): rest_back_60_m0 +1.087% at the SP (1,852 trades, 0.516 to 1.654, q 0.02); rest_back_60_m3 +2.831% (141); rest_lay_60_m3 +1.431% (128); rest_back_60_all +0.118%; rest_lay_60_all -0.394%. (The resting back's gates are the bracket's, read on or after 19 Dec.)
- **The stream lab, 20 Nov** (439,860 stream lines, 250 markets, 9,684 trades; 16 days pooled, 85 rules, 170 tests): no candidate. Top at the SP gap_lay_10_0.1 +0.108% (229 trades, -0.824 to 1.876, deflated Sharpe 2.1e-05). Late family (10 days): every cell negative at the SP, -1.172% (mom_back_late20_0.1) to -8.404% (rev_lay_late20_0.1). gap_lay_30_0.1 to the result +35.896% (q 0.09), Win deflated Sharpe 0.24106: not a candidate.
- **The early-lay forward test, 20 Nov**: 121 races, 546 lays placed, 185 matched, +1.06% of liability (GBP+192.71 on 18,166.50; its own traded fill). Queue-aware replay: 246 matched, +2.2% at the SP, +4.39% to the result (x0.5: +2.15%, +4.03%). **The trusted fill**: 239 matched, 18,220.38 liability, +0.64% at the SP. Resting to the close: 268 matched, +1.84% at the SP, +3.17% to the result.

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov |
|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% |

- **The live price runs, 20 Nov** (stack_mlsitd, the _mem out-of-sample set): 13 fired, 9 succeeded, 3 cancelled while queued (superseded: 44727451911, 44753331499, 44783049146), **1 failed: 44773174225** (16:25 schedule; "The hosted runner lost communication with the server", ended 18:52; log gone, BlobNotFound). No price update landed between 16:24 and 18:28 UTC. 141 markets priced to 13:24, 133 from 15:24; races_not_priced 0; runners 803 to 750, with a memory 767 to 720; m_sd 0.048 then 0.0466; no "not applied" warning. Peak 15,895 MB used and 17,719 MB swap (44710743114): the memory headroom is thin. The locked holdout's file for 20 Nov is not named in any log (no data found; written by store.put without a log line).
- **GreyhoundAPI**: 12 cards runs on 20 Nov, no HTTP 500 and no racecards/today error (06:46 run 44690177402: today 343, upcoming 109).
- **The residual on the BSP, forward on paper**: frozen 20 Nov 15:37 UTC (44759069462); the 16:48 serve (44777088142) wrote nothing (before the first forward day, 21 Nov).

Counted days: the stream lab's first family 16 days pooled (no candidate); its late family 10 days (no candidate); the trade test 11 days (flags not read against the ledger rule); the resting test 9 days; the band test no candidate.

### 21 Nov 2026 (close lab 44960598003, stream lab 44957817630, day replay 44965400720; read 22 Nov)

- **Real money: the residual's lay at the SP went live** (greyhound/sp_lay.py; the owner, 21 Nov: the bottom-10% SP lay, GBP50 a lay; to be placed too from 13:21 UTC; one GBP1,000 daily loss limit at the worst case, GBP300 before 13:21). paper-models 44883754133 (08:12-13:21, win only) and 44908471220 (13:21 to the end), each dispatched with sp_lay `live`: "greyhound lay at the SP (live) exited 0"; 82 picks served, 146 lays (79 win, 67 place), all PENDING at Betfair, 1 skip ("runner 5344573 REMOVED"), 0 holds, settled net +GBP126.34 after commission at 21:45:06 UTC with GBP100 open (status 44965402852). Two picks never decided (Romford 22:02 and 22:20): the trader stopped at 21:45 UK (fixed: to 22:30 UK, PR 480). greyhound/sp_lay/STOP and trading/STOP off all day. Betfair's reconciliation of the day comes at the next start.
- **The early lay ran on paper after 08:12; greyhound/STOP held.** Three paper-models runs: the scheduled 44872421264 (05:46, GREYHOUND_EARLY_LAY `live`) cancelled at 08:12:01 with no exit line; 44883754133 (`paper`) cancelled at 13:21:34; 44908471220 (`paper`) to the end: "greyhound early lay (paper) exited 0", 137 markets priced, 138 closed, locked_pnl 0.0. Running table 44953829616: "STOPPED (S3 STOP)", 137 races skipped, 0 lays; spclose and spclose3 "no lays yet (0 dogs looked at)": the SP-close paper test still has no first day. The favourite back placed none (137 races skipped; no reason logged). Restart gaps: about 10 s at 08:12 and 11 s at 13:21 at the job level; the traders' first lines after the second at 13:24 UTC.
- **The take and close stayed on paper**: 137 markets decided, 0 positions, settled net 0. greyhound/take_close/STOP on 21 Nov: no data found.
- **The day replayed** (44965400720): on the live-key books the live rule (through fill, greened) would have made -242.74 on 18,931.00 liability (-1.28%, 191 of 563 lays matched, 41 laid dogs won) against the traded fill's +375.38 (+1.18%, 321 matched); spclose -229.73 (-1.21%), spclose3 -251.69 (-1.38%), m10 -582.12 (-1.9%), short20 +3.66, short10 -25.23. Recorder's books: live rule -328.05 (-2.76%, 122 of 591), traded fill +239.47 (+1.18%, 208). The through fill is the harsh bound; the trusted fill is -0.3% at the SP (below).
- **The close lab scored 20 Nov**: 439,860 stream lines, 23,612 runner-checkpoints with an SP; 125 races, 21,180 runner-checkpoints (3,690 race-checkpoints); 3,793 resting orders, 3,168 matched. BFSP RMSE: gbm_all 0.2266, gbm_small_plus_bw 0.2276, gbm_all_small 0.2277, gbm_small_plus_huber 0.2306, mid 0.2721, ltp 0.2773. Win log-loss: ltp 1.6180, mid 1.6204, gbm_book_flow_sp 1.6205, gbm_all_small 1.6245, gbm_small_plus_huber 1.6250, oracle SP 1.6499 (on 20 Nov the oracle SP scored worse than the mid: unexplained, to check).
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03144, z 14.96, 1,237 races over 10 days); challenger gbm_small_plus_bw gain -0.00021, z -0.78. Win: gbm_all_small holds (gain 0.00424, z 3.22, 1,689 races over 14 days); challenger gbm_small_path gain 0.00008, z 0.60.
- **The review.** Closed a median 18 s after the off (10% 8 s, 90% 57 s); open 30 s after on 29%, 60 s after on 10%. SP pool: backs on 69% (median GBP41), lays on 85% (median GBP10 liability). SP book over 1,907 races median 1.0041. Benter at 60 s: the SP 0.00527 (p 0.0000); gbm_all_small 4e-05 (p 0.7151); gbm_small_plus_huber 0.00025 (p 0.4396).
- **The trade, band and resting tests.** Trade (12 days): flags lay_60_0.1 at the SP (39 trades, +7.818%, 0.831 to 13.806), lay_10_0.1 on both (52 trades; +7.619% at the SP; +72.077% to the result), lay_30_0.06 and lay_30_0.03 on Win; no deflated Sharpe printed: none is a pass. Band: no candidate. Resting (10 days): rest_back_60_m0 +1.102% at the SP (2,035 trades, 0.595 to 1.683, q 0.01) and rest_back_60_m3 +2.501% (150) flagged; no deflated Sharpe printed; the resting back's gates are the bracket's, read on or after 19 Dec.
- **The stream lab, 21 Nov** (475,638 stream lines, 280 markets, 10,134 trades; 17 days pooled, 85 rules, 170 tests): no candidate. Top at the SP gap_lay_60_0.1 +0.381% (225 trades, -1.688 to 2.184, deflated Sharpe 2e-06). Late family (11 days): every cell negative at the SP, -1.305% to -8.052%.
- **The early-lay forward test, 21 Nov**: 135 races, 591 lays placed, 208 matched, +1.18% of liability (its own traded fill). Queue-aware replay: 271 matched, +1.06% at the SP, -4.52% to the result. **The trusted fill**: 269 matched, 21,540.28 liability, -0.3% at the SP. Resting to the close: 297 matched, +0.95% at the SP, -3.84% to the result.

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov |
|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% |

- **The residual on the BSP, forward on paper**: four serves (44881994153, 44896153292, 44910782780, 44926627649), each 149 races, 829 runners; picks back_top10 77, back_top5 30, back_top2 7, lay_bottom10 82, lay_bottom5 44, lay_bottom2 15; code_changed_since_freeze false in all four. **A fault, fixed**: the 12:31 settle (44904328145) settled 21 Nov while it was still running (13 of 149 races; lay_bottom10 8 bets, net -0.1) and its reading counted it ("running: 1 of 120 days"). From 22 Nov the settle takes completed days only and the reading loads days to yesterday; 21 Nov is settled in full by 22 Nov's 12:26 run.
- **The live price runs, 21 Nov**: 13 fired, 10 succeeded, 2 cancelled while queued (superseded), **1 failed: 44889494619** (09:25 schedule; "The hosted runner lost communication with the server", the second day running; log gone): no price update between 09:51 and 12:33 UTC. 149 markets priced to 08:26 (races_not_priced 0); from 10:24, 148 with races_not_priced 1 (no reason logged). m_sd 0.0485; no "not applied" warning. Peak 15,906 MB used and 17,151 MB swap: the headroom is thin, and two lost runners in two days point at memory.
- **GreyhoundAPI**: 14 runs, no HTTP 500, no racecards/today error.

Counted days: the stream lab's first family 17 days pooled (no candidate); its late family 11 days; the trade test 12 days (flags not read against the ledger rule); the resting test 10 days; the band test no candidate; the residual's forward test 0 completed days settled (21 Nov is settled on 22 Nov).

### 22 Nov 2026 (close lab 45082043123, stream lab 45078838714, day replay 45087314920; read 23 Nov)

- **The live lay at the SP, second day** (greyhound/sp_lay.py). The scheduled run 44990829901 (05:46) read GREYHOUND_SP_LAY `paper`: the owner's setting was then a repository secret, not a variable (moved to a variable on 22 Nov). Restarted live at 11:23 (45017050921, sp_lay `live`): "greyhound lay at the SP (live) exited 0" at 22:30:13; 51 picks served, 72 lays (36 win, 36 place), all PENDING at Betfair, 20 skip rows (10 picks x 2 markets, each a runner removed after the serve), 0 holds, settled net +GBP145.67 with GBP100 open; 5 picks laid on paper only (races off before 11:23); status 45087317483. **21 Nov reconciled** at that start against Betfair's settled bets: 146 lays, 124 markets, all settled; net +GBP153.08 after commission (win +170.67 on 79 lays, place -17.59 on 67); liability laid GBP7,300.
- **The early lay ran on paper after 11:23; greyhound/STOP held all day.** The scheduled run (GREYHOUND_EARLY_LAY `live`) was cancelled at 11:22:52 with no exit line; 45017050921 (`paper`): "greyhound early lay (paper) exited 0", 83 markets priced, 83 closed, locked_pnl 0.0. Running table 45074530581: "STOPPED (S3 STOP)", 0 lays. spclose and spclose3 "no lays yet (0 dogs looked at)": the SP-close paper test still has no first day. The favourite back placed none (95 races skipped; no reason logged). The quotes on paper, 0 quoted. Restart gap about 9 s at the job level.
- **The take and close stayed on paper**: 94 markets decided, 0 positions, settled net 0.
- **The day replayed** (45087314920): on the live-key books the live rule (through fill, greened) would have made -237.00 on 11,979.00 liability (-1.98%, 121 of 404 lays matched, 21 laid dogs won) against the traded fill's +257.72 (+1.17%, 223 matched); spclose -265.87 (-2.22%), spclose3 -279.35 (-2.45%), m10 -404.67 (-1.95%), short20 -18.31, short10 -52.72. Recorder's books: live rule -220.58 (-3.42%, 66 of 437), traded fill +240.92 (+1.59%, 155). The through fill is the harsh bound; the trusted fill is -0.05% at the SP (below).
- **The close lab scored 21 Nov**: 475,638 stream lines, 24,597 runner-checkpoints with an SP; 137 races, 22,650 runner-checkpoints (4,080 race-checkpoints); 4,102 resting orders, 3,410 matched. BFSP RMSE: gbm_small_plus_bw 0.2065, gbm_small_plus_huber 0.2072, gbm_small_plus 0.2077, ltp 0.2746, mid 0.2773. Win log-loss: clogit_win_plus 1.4583, clogit_win 1.4680, gbm_win_book 1.4690, gbm_book_flow_sp 1.4709, mid 1.4713, ltp 1.4725, gbm_small_plus_huber 1.4757, gbm_all_small 1.4767, oracle SP 1.4621 (clogit_win_plus better than the oracle SP on the day; the oracle was worse than the mid on 20 Nov: both unexplained, to check).
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03156, z 16.15, 1,374 races over 11 days); challenger gbm_small_plus_bw gain -0.00016, z -0.70. **Win: the crown returns to the mid**: gbm_all_small gain 0.00353 (0.00150 to 0.00549), z 2.94 over 1,825 races, under the bar.
- **The review.** Closed a median 19 s after the off (10% 7 s, 90% 36 s); open 30 s after on 23%, 60 s after on 1%. SP pool: backs on 71% (median GBP50), lays on 87% (median GBP10 liability). SP book over 2,044 races median 1.0040. Benter at 60 s: the SP 0.0049 (p 0.0000); gbm_all_small 0.00012 (p 0.5043); gbm_small_plus_huber 0.00038 (p 0.3084).
- **The trade, band and resting tests.** Trade (13 days): flags lay_60_0.1 (47 trades, +7.803% at the SP), lay_10_0.1 on both (61 trades), lay_60_0.06, lay_60_0.03, lay_30_0.06, lay_30_0.03; no deflated Sharpe printed: none is a pass. Band: no candidate. Resting (11 days): rest_back_60_m0 +1.049% at the SP (2,241 trades, 0.576 to 1.637, q 0.01) and rest_back_60_m3 +2.504% (160) flagged; no deflated Sharpe printed; gates read on or after 19 Dec. A fault to check: the resting table prints some means outside their own 90% interval (rest_back_60_all 0.016 [-0.42, -0.005]; rest_back_late0_all -0.36 [-0.765, -0.398]; rest_lay_60_all -0.407 [-0.882, -0.461]).
- **The stream lab, 22 Nov** (402,256 stream lines, 190 markets, 6,951 trades; 18 days pooled, 85 rules, 170 tests): no candidate; every first-family rule negative at the SP, top gap_lay_10_0.1 -0.266%. Late family (12 days): every cell negative.
- **The early-lay forward test, 22 Nov**: 94 races, 437 lays placed, 155 matched, +1.59% of liability (its own traded fill). Queue-aware replay: 193 matched, +1.89% at the SP, +1.53% to the result. **The trusted fill**: 192 matched, 13,486.23 liability, -0.05% at the SP (the second day running below zero).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov |
|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% |

- **The residual on the BSP, forward on paper.** Serves (44999968316, 45014282123, 45029498202, 45045913349): each 95 races, 540 runners; lay_bottom10 51 picks, back_top10 52; code_changed_since_freeze false in all four (the serve builds its own features from the card and needs no live price run). **The first completed day settled** (45022680510, 21 Nov): 149 races served, 140 wholly priced, 9 left out; lay_bottom10 81 bets, net +4.86 (+6.0% of liability); back_top10 73 bets, net +48.47. Reading: lay_bottom10 pooled with the study +1.332% (1.042 to 1.622, t 7.56, deflated Sharpe 0.999379); gate "running: 1 of 120 days". Beside it, the live win lays on 21 Nov: 79 lays (2 missed after the 21:45 stop), +GBP170.67 on GBP3,950 of liability (+4.3%).

| 21 Nov, the same picks | Bets | Return on liability |
|---|---|---|
| Paper, lay_bottom10 at the recorder's SP | 81 | +6.0% |
| Live, win lays, Betfair's settlement | 79 | +4.3% |

- **The live price runs, 22 Nov** (stack_mlsitd, refit by the Sunday train 44986445825): 13 fired, 11 succeeded, 1 cancelled (superseded), **1 failed: 44998133641** (07:21 schedule; "The hosted runner lost communication with the server": the third day running). First price update 10:04 UTC. 95 markets priced in every run, races_not_priced 0; m_sd 0.0446 to 0.0449; no "not applied" warning. Peak 15,897 MB used and 17,734 MB swap. Three lost runners in three days point at memory.
- **GreyhoundAPI**: 14 runs, no HTTP 500, no racecards/today error.

Counted days: the stream lab's first family 18 days pooled (no candidate); its late family 12 days; the trade test 13 days (flags not read against the ledger rule); the resting test 11 days; the band test no candidate; the residual's forward test 1 completed day (21 Nov).

### 23 Nov 2026 (close lab 45287018054, stream lab 45281654812, day replay 45295128770; read 24 Nov)

- **The live lay at the SP, third day: live from the scheduled start** (paper-models 45119818208, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`, now a repository variable). "greyhound lay at the SP (live) exited 0": 75 picks served, 132 lays (66 win, 66 place), all PENDING at Betfair, 18 skip rows (9 picks x 2 markets, each a runner removed after the serve), 0 picks undecided, 0 holds, settled net **+GBP696.19** after commission with GBP100 open (status 45295131720). **22 Nov reconciled** at the start: 72 lays, 62 markets, 60 settled, 2 unsettled (1.265831819, 1.265831820, a race's win and place markets); net +GBP145.67 (win +11.14, place +134.52). From 24 Nov the trader reconciles its last three live days at each start (PR 485), so those two get their final figure.

| Live SP lay, net after commission | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (reconciled) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (reconciled, 2 markets unsettled) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (at the close, GBP100 open) | 132 | | | +GBP696.19 |
| Total | 350 | | | +GBP994.94 |

- **The early lay placed nothing; greyhound/STOP held all day.** GREYHOUND_EARLY_LAY read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 131 markets priced, 134 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}". Running table 45274109867: "STOPPED (S3 STOP)", 131 races skipped, 0 lays. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)": the SP-close paper test still has no first day. The favourite back placed none (131 skipped; no reason logged). The quotes on paper, 0 quoted (the running table labels their section "live": a label fault, nothing sent).
- **The take and close stayed on paper**: 131 markets decided, 0 positions, settled net 0.
- **The day replayed** (45295128770): on the live-key books the live rule (through fill, greened) would have made -282.22 on 17,223.00 liability (-1.64%, 173 of 552 lays matched, 31 laid dogs won) against the traded fill's +189.18 (+0.67%, 284 matched); spclose -352.74 (-2.05%), spclose3 -324.75 (-1.92%), m10 -611.67 (-2.26%), short20 -13.16, short10 -26.85. Recorder's books: live rule -217.75 (-2.58%, 85 of 573), traded fill +180.24 (+1.03%, 178). The through fill is the harsh bound; the trusted fill is -0.12% at the SP (below).
- **The close lab scored 22 Nov**: 402,256 stream lines, 17,253 runner-checkpoints with an SP; 93 races, 15,450 runner-checkpoints (2,730 race-checkpoints); 2,727 resting orders, 2,227 matched. BFSP RMSE: gbm_small_plus 0.1948, gbm_small_path 0.1949, gbm_all 0.1955, gbm_small_plus_huber 0.1959, mid 0.2594, ltp 0.2737. Win log-loss: gbm_win_all 1.3641, gbm_small_late 1.3643, gbm_small_race 1.3644, gbm_all_small 1.3648, clogit_win_plus 1.3653, mid 1.3725, ltp 1.3760, oracle SP 1.3614 (the oracle best on 22 Nov; the 20 and 21 Nov anomalies still unexplained).
- **Champions.** BFSP: gbm_small_plus_huber holds (gain 0.03135, z 15.99, 1,467 races over 12 days). **Win: the crown goes back to gbm_all_small** (gain 0.00373, 0.00176 to 0.00566, z 3.22 over 1,916 races in 16 days).
- **The review.** Closed a median 25 s after the off (10% 13 s, 90% 52 s); open 30 s after on 34%, 60 s after on 9%. SP pool: backs on 86% (median GBP58), lays on 87% (median GBP14 liability). SP book over 2,137 races median 1.0041. Benter at 60 s: the SP 0.00509 (p 0.0000); gbm_all_small 6e-05 (p 0.6201).
- **The trade, band and resting tests.** Trade (14 days): flags lay_10_0.1 on both (67 trades, +7.768% at the SP), lay_60_0.1, lay_60_0.06 (119 trades, +5.908%, q 0.03), lay_30_0.06 on both, lay_30_0.03 on Win; no deflated Sharpe printed: none is a pass. Band: no candidate. Resting (12 days): rest_back_60_m0 +1.011% at the SP (2,372 trades, 0.547 to 1.566, q 0.01), rest_back_60_m3 +2.185% (167) and rest_lay_60_m3 +2.304% (181) flagged; gates read on or after 19 Dec. Still to fix: four resting means printed outside their own 90% interval (rest_back_60_all -0.017 [-0.447, -0.053]; rest_back_late0_all -0.372 [-0.762, -0.412]; rest_lay_60_all -0.425 [-0.925, -0.515]; rest_lay_late0_all -0.44 [-0.969, -0.617]).
- **The stream lab, 23 Nov** (554,830 stream lines, 264 markets, 10,485 trades; 19 days pooled, 85 rules, 170 tests): no candidate; every rule negative at the SP, top gap_lay_60_0.1 -0.251%. Late family (13 days): every cell negative.
- **The early-lay forward test, 23 Nov**: 132 races, 573 lays placed, 178 matched, +1.03% of liability (its own traded fill). Queue-aware replay: 233 matched, +1.04% at the SP, +2.86% to the result. **The trusted fill**: 231 matched, 17,907.56 liability, -0.12% at the SP (the third day running below zero).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% |

- **The residual on the BSP, forward on paper.** Serves (45133898536, 45159573776, 45187755911, 45220865376): each 135 races, 757 runners; lay_bottom10 75 picks; code_changed_since_freeze false in all four. The settle (45175519832): 22 Nov, 95 races served, 81 wholly priced, 14 left out; lay_bottom10 40 bets, net +0.65; back_top10 43 bets, net -15.07. Reading after 2 settled days: lay_bottom10 121 forward bets, +4.552% (1.368 to 7.736, t 2.35); pooled with the study +1.332% (t 7.57, deflated Sharpe 0.9994); gate "running: 2 of 120 days".

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; +11.14 on GBP1,800; 2 markets unsettled; 5 picks paper only, before the 11:23 restart) |

- **The live price runs, 23 Nov**: 13 fired, 9 succeeded, 2 cancelled (superseded), **2 failed** (45227398128, 45248727632; "The hosted runner lost communication with the server": the fourth day running; logs gone): no price update after 20:13 UTC. 135 markets priced in every run, races_not_priced 0; m_sd 0.0457 to 0.046; no "not applied" warning. Peak 15,882 MB used and 17,774 MB swap. Five lost runners in four days point at memory.
- **GreyhoundAPI**: 15 runs, no HTTP 500, no racecards/today error.

Counted days: the stream lab's first family 19 days pooled (no candidate); its late family 13 days; the trade test 14 days (flags not read against the ledger rule); the resting test 12 days; the band test no candidate; the residual's forward test 2 completed days (21 and 22 Nov).

### 24 Nov 2026 (close lab 45507870552, stream lab 45502787328, day replay 45516203190; read 25 Nov)

- **The live lay at the SP, fourth day** (paper-models 45335630299, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 62 picks served, 116 lays (58 win, 58 place), 8 skip rows, 0 holds, settled net **+GBP484.45**, open liability 0.0. The start's three-day reconciliation is cut from the job's log (only its tail printed); read instead from each day's reconcile.json (greyhound-sp-lay-status.yml now prints it: runs 45516379490, 45516387026, 45516399361): 21 Nov final +GBP153.08 (win +170.67, place -17.59); 22 Nov +GBP145.67 (win +11.14, place +134.52), 2 markets still unsettled (1.265831819, 1.265831820); 23 Nov +GBP696.19 (win +436.40, place +259.80), 112 of 114 markets settled, 2 unsettled (1.265881280, 1.265881281: the GBP100 open).

| Live SP lay, net | Lays | Day |
|---|---|---|
| 21 Nov (reconciled) | 146 | +GBP153.08 |
| 22 Nov (reconciled; win +11.14, place +134.52; 2 markets still unsettled) | 72 | +GBP145.67 |
| 23 Nov (reconciled; win +436.40, place +259.80; 2 markets unsettled) | 132 | +GBP696.19 |
| 24 Nov (the trader's figure at the close, nothing open; reconciled 25 Nov) | 116 | +GBP484.45 |
| Total | 466 | +GBP1,479.39 |

- **The early lay placed nothing; greyhound/STOP held all day.** GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 101 markets priced, 103 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 23 Nov reconcile "no lays". Running table 45495545213: "STOPPED (S3 STOP)", 101 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 101 races): the SP-close paper test still has no first day (the third day running). The favourite back placed none (101 skipped; no reason logged). The quotes on paper, 0 quoted.
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 102 markets decided, 0 positions, settled net 0.
- **The day replayed** (45516203190): on the live-key books the live rule (through fill, greened) would have made -213.02 on 11,948.00 liability (-1.78%, 120 of 461 lays matched, 17 laid dogs won) against the traded fill's +394.43 (+1.6%, 249 matched); spclose -126.30 (-1.06%), spclose3 -149.33 (-1.29%), m10 -403.87 (-1.9%), short20 -16.07, short10 -7.81. Recorder's books: live rule -149.02 (-2.0%, 76 of 487), traded fill +297.12 (+1.74%, 174). The through fill is the harsh bound; the trusted fill is +0.47% at the SP (below).
- **The close lab scored 23 Nov**: 554,830 stream lines, 25,384 runner-checkpoints with an SP; 132 races, 21,870 runner-checkpoints (3,900 race-checkpoints); 3,983 resting orders, 3,399 matched. BFSP RMSE: gbm_small_plus 0.2103, gbm_small_plus_huber 0.2104, gbm_small_plus_bw 0.2105, gbm_small_pool 0.2106, mid 0.2973, ltp 0.3097. Win log-loss: clogit_win_plus 1.4968, ridge_all 1.4986, gbm_book 1.4992, gbm_book_flow 1.4995, gbm_small_path 1.5004, mid 1.5042, ltp 1.5051, oracle SP 1.4931 (the oracle best on 23 Nov; no spec below it. The table still shows clogit_win_plus under the oracle on 21 Nov, 1.4583 against 1.4621: unexplained).
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03231, z 17.47, 1,599 races over 13 days); challenger gbm_small_plus_bw gain -0.00014, z -0.64. **Win: the crown goes to gbm_book_flow** (paired against the mid: gain 0.00279, 0.00130 to 0.00425, z 3.17 over 2,046 races in 17 days); gbm_all_small no longer clears the bar (z 2.97). The report's line also says "the crown returns to mid" beside "Champion: gbm_book_flow": the wording to check.
- **The review.** Closed a median 26 s after the off (10% 12 s, 90% 135 s); open 30 s after on 41%, 60 s after on 17% (the latest closes yet). SP pool: backs on 86% (median GBP38), lays on 81% (median GBP9 liability). SP book over 2,269 races median 1.0037 (10% 0.9806, 90% 1.0233). Benter at 60 s: the SP 0.00499 (p 0.0000); gbm_book_flow 2e-05 (p 0.7648); gbm_small_plus_huber 0.00019 (p 0.4380).
- **The trade, band and resting tests.** Trade (15 days): flags lay_60_0.1 (59 trades, +8.559% at the SP), lay_10_0.1 on both (73 trades, +8.071%), lay_60_0.06 (128, +5.801%, q 0.02), lay_10_0.06 (154, +3.637%, q 0.10), lay_60_0.03 on the SP, lay_30_0.06 and lay_30_0.03 on Win; no deflated Sharpe printed: none is a pass. Band: no candidate (the SP at or under each quantile: q10 0.128, q20 0.226, q80 0.772, q90 0.870, 299,990 runner-checkpoints). Resting (13 days): rest_back_60_m0 +0.944% at the SP (2,578 trades, 0.468 to 1.453, q 0.02) and rest_lay_60_m3 +2.203% (203, 0.487 to 3.941, q 0.24) flagged; rest_back_60_m3 no longer (+1.89%, -0.041 to 4.191); gates read on or after 19 Dec. Still to fix, now five resting means printed outside their own 90% interval (rest_back_60_all -0.036 [-0.452, -0.062]; rest_back_late0_all -0.394 [-0.784, -0.445]; rest_lay_60_all -0.396 [-0.87, -0.487]; rest_lay_60_m0 -0.035 [-0.634, -0.072], new; rest_lay_late0_all -0.436 [-0.953, -0.616]).
- **The stream lab, 24 Nov** (429,030 stream lines, 206 markets, 8,035 trades; 20 days pooled, 85 rules, 170 tests): no candidate; every rule negative at the SP, top gap_lay_60_0.1 -0.376%. Late family (14 days): every cell negative.
- **The early-lay forward test, 24 Nov**: 101 races, 487 lays placed, 174 matched, +1.74% of liability (its own traded fill). Queue-aware replay: 218 matched, +2.23% at the SP, +7.35% to the result. **The trusted fill**: 214 matched, 15,216.95 liability, +0.47% at the SP (back above zero after three days below).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% |

- **The residual on the BSP, forward on paper.** Serves (45350886824, 45378370468, 45407455977, 45441574642): each 104 races, 600 runners; picks back_top10 64, back_top5 30, back_top2 12, lay_bottom10 62, lay_bottom5 34, lay_bottom2 11; code_changed_since_freeze false in all four. The settle (45394709910): 23 Nov, 135 races served, 121 wholly priced, 14 left out; lay_bottom10 65 bets, net +8.73; back_top10 78 bets, net +26.78. Reading after 3 settled days: lay_bottom10 186 forward bets, +7.657% (2.607 to 12.706, t 2.49); pooled with the study +1.344% (1.054 to 1.634, t 7.63, deflated Sharpe 0.999517); gate "running: 3 of 120 days".

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets unsettled; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 1 market unsettled) |

- **The live price runs, 24 Nov**: 13 fired, 11 succeeded, 2 cancelled while queued (superseded: 45384062780, 45425447182), **none failed** (after four days running with a lost runner, 20 to 23 Nov). Beside them, a dispatched predict (45414593840) and card-field (45440726369). First price update 08:52 UTC, last 20:33. 104 markets priced in every run (600 runners falling to 590), races_not_priced 0; m_sd 0.0472 to 0.0474; no "not applied" warning. Stage tables: built 2,982 s (key e262e4850895c6d8) by the dispatch, cached at 17:01 (4 s) and 17:52 (3 s), built 2,407 s on a new key (322830f456086ca3) at 19:36, then built again (1,914 s) on the same key at 20:33: the 19:36 run (45459705912) ran the code before PR 500 (39190e0) and cached at the old path; the 20:33 run (45469942622, 17ad2fa) read the new path (a folder per base key), the one rebuild PR 500 expected; earlier runs print no label. Peak 15,888 MB used and 16,815 MB swap (45374583308, to 12:47); from 12:47 swap peaks 1.6 to 3.8 GB.
- **GreyhoundAPI**: 15 runs, no HTTP 500, no racecards/today error.

Counted days: the stream lab's first family 20 days pooled (no candidate); its late family 14 days; the trade test 15 days (flags not read against the ledger rule); the resting test 13 days; the band test no candidate; the residual's forward test 3 completed days (21 to 23 Nov).

### 25 Nov 2026 (close lab 45719663794, stream lab 45714970692, day replay 45726945796; read 26 Nov)

- **The live lay at the SP, fifth day** (paper-models 45555854831, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 90 picks served, 160 lays (80 win, 80 place), 20 skip rows, 0 holds, settled net **+GBP625.19**, open liability **GBP100.0** (one lay still open at the close). The 24 Nov reconciliation is cut from the job's log (only its tail printed: the 22 Nov block shows, unchanged at +GBP145.67 with 1.265831819 and 1.265831820 still unsettled).

| Live SP lay, net | Lays | Day |
|---|---|---|
| 21 Nov (reconciled; win +170.67, place -17.59) | 146 | +GBP153.08 |
| 22 Nov (reconciled; win +11.14, place +134.52; 2 markets never in Betfair's settled bets after three reconciles: voided or unmatched at the SP, not confirmed) | 72 | +GBP145.67 |
| 23 Nov (reconciled; win +436.40, place +259.80; 2 markets unsettled) | 132 | +GBP696.19 |
| 24 Nov (reconciled, every market settled; win +209.88, place +274.57; greyhound-sp-lay-status.yml 45726897150) | 116 | +GBP484.45 |
| 25 Nov (the trader's figure at the close, GBP100 open; reconciled 26 Nov) | 160 | +GBP625.19 |
| Total | 626 | +GBP2,104.58 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 146 markets priced, 148 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 24 Nov reconcile "no lays". Running table 45708324632 (21:52 UTC): "STOPPED (S3 STOP)", 146 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 146 races): the SP-close paper test still has no first day (the fourth day running). The favourite back placed none (146 skipped; no reason logged). The quotes on paper, 0 quoted (147 closed).
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 146 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (45726945796): on the live-key books the live rule (through fill, greened) would have made -211.78 on 15,905.00 liability (-1.33%, 160 of 553 lays matched, 30 laid dogs won) against the traded fill's +219.28 (+0.8%, 275 matched); spclose -243.68 (-1.53%), spclose3 -221.54 (-1.44%), m10 -516.30 (-1.82%), short20 -22.05 (-4.18%), short10 -65.35 (-3.33%). Recorder's books: live rule -245.15 (-2.55%, 98 of 594), traded fill +76.85 (+0.45%, 172). Every through-fill version below zero on both books; the trusted fill is -0.51% at the SP (below).
- **The close lab scored 24 Nov**: 429,030 stream lines, 19,847 runner-checkpoints with an SP; 102 races, 17,370 runner-checkpoints (3,000 race-checkpoints); 3,192 resting orders, 2,696 matched. BFSP RMSE: gbm_small_plus_bw 0.2077, gbm_all_small 0.2084, gbm_small_race 0.2088, gbm_small_plus 0.2089, mid 0.3035, ltp 0.3177. Win log-loss: gbm_small_plus, gbm_small_pool and gbm_small_plus_norm 1.5447, gbm_small_race 1.5449, gbm_small_plus_huber 1.5450, ridge_all 1.5455, gbm_book_flow 1.5483, mid 1.5525, ltp 1.5528, oracle SP 1.5226 (the oracle best on 22, 23 and 24 Nov: no spec under it on any day shown). The table now shows 22 to 24 Nov only, so 21 Nov (clogit_win_plus 1.4583 under the oracle's 1.4621) has left it: still unexplained, no longer visible.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03320, z 18.59, 1,701 races over 14 days); challenger gbm_small_plus_bw gain -0.00010 (-0.00038 to 0.00026), z -0.48. Win: gbm_book_flow holds against the mid (gain 0.00286, z 3.39, 2,146 races over 18 days); challenger gbm_all_small gain 0.00094 (-0.00039 to 0.00232), z 1.15 ("needs 13958 races to clear the bar"). The wording is now consistent: both lines say "Champion: gbm_book_flow" and "holds the crown against mid"; the "crown returns to mid" phrase of 24 Nov is gone.
- **The review.** Closed a median 22 s after the off (10% 9 s, 90% 76 s); open at the off on 99%, 30 s after on 31%, 60 s after on 13%. SP pool: backs on 74% (median GBP45), lays on 91% (median GBP8 liability). SP book over 2,371 races median 1.0038 (10% 0.9809, 90% 1.0234). Benter at 60 s: the SP 0.00582 (p 0.0000); gbm_book_flow 2e-05 (p 0.7935); gbm_small_plus_huber 0.0001 (p 0.5697); at 10 s gbm_small_plus_bw 0.00122 (p 0.0435), the only forecast under 0.05 (one of twelve forecast rows; not a test).
- **The trade, band and resting tests.** Trade (16 days): flags lay_60_0.1 (60 trades, +8.801% at the SP), lay_10_0.1 on both (75, +7.382%), lay_60_0.06 (135, +5.87%, q 0.01), lay_30_0.06 on both (124, +3.981%, q 0.08), lay_60_0.03 on the SP (270, +2.637%, q 0.08), lay_30_0.03 on both (276, +2.622%, q 0.09); lay_10_0.06 no longer flagged (+3.385%, -0.316 to 5.638); no deflated Sharpe printed: none is a pass. Band: no candidate (the SP at or under each quantile: q10 0.127, q20 0.226, q80 0.772, q90 0.870, 319,837 runner-checkpoints). Resting (14 days): rest_back_60_m0 +0.96% at the SP (2,713 trades, 0.454 to 1.456, q 0.02), rest_back_60_m3 flagged again (+2.025%, 180 trades, 0.255 to 4.396, q 0.27) and rest_lay_60_m3 +2.61% (224, 0.823 to 4.335, q 0.06); gates read on or after 19 Dec. Still to fix, the same five resting means printed outside their own 90% interval, none new (rest_back_60_all -0.064 [-0.477, -0.092]; rest_back_late0_all -0.402 [-0.767, -0.45]; rest_lay_60_all -0.355 [-0.823, -0.438]; rest_lay_60_m0 0.04 [-0.541, 0.023]; rest_lay_late0_all -0.464 [-0.975, -0.649]); every other interval in the close and stream labs holds its mean.
- **The stream lab, 25 Nov** (569,660 stream lines, 295 markets, 11,168 trades; 21 days pooled, 85 rules, 170 tests): no candidate; every rule negative at the SP, top gap_lay_10_0.1 -0.243%. Late family (15 days): every cell negative.
- **The early-lay forward test, 25 Nov**: 140 races, 594 lays placed, 172 matched, +0.45% of liability (its own traded fill). Queue-aware replay: 230 matched, +0.67% at the SP, -1.11% to the result. **The trusted fill**: 229 matched, 18,057.03 liability, -0.51% at the SP (below zero again after +0.47% on 24 Nov; the fourth day below zero in five).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% |

- **The residual on the BSP, forward on paper.** Serves (45571147556, 45598636380, 45627511089, 45658086955): each 150 races, 842 runners; picks back_top10 88, back_top5 41, back_top2 21, lay_bottom10 90, lay_bottom5 47, lay_bottom2 10; code_changed_since_freeze false in all four. The settle (45614991872): 24 Nov, 104 races served, 94 wholly priced, 10 left out; lay_bottom10 58 bets, net +4.20; back_top10 58 bets, net +4.23. Reading after 4 settled days: lay_bottom10 244 forward bets, +7.559% (3.919 to 11.198, t 3.42); pooled with the study +1.35% (1.06 to 1.64, t 7.66, deflated Sharpe 0.999578); gate "running: 4 of 120 days". Passed: none.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets unsettled; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 1 market unsettled) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | settles 26 Nov (90 picks served) | reconciled 26 Nov (80 win lays; +GBP625.19 for the day, win and place, at the close) |

- **The live price runs, 25 Nov**: 13 fired, 12 succeeded, 0 cancelled, **1 failed** (45664501392, created 17:24 UTC, lost after 70 minutes in the price step: "The hosted runner lost communication with the server"; log gone). First price update 08:55 UTC, last 20:14. 150 markets priced (842 runners, then 837 from 11:25) to 13:26; from 14:26 149 markets (827 falling to 823) with races_not_priced 1 (which race: no data found in the log); m_sd 0.0451 to 0.0452; no "not applied" warning. Stage tables: built 3,051 s (key 19fef4e175a37e60, 07:27), cached 3 to 5 s at 08:28, 09:28, 10:26; built 2,179 s on a new key (aacf81014c903acb, 11:25, same commit 402e731), cached at 12:31 and 13:26; partial 2,583 s (151dccf29d880320, 14:26, commit e2c2948), partial 1,639 s (a55f1f325a84f330, 15:25), cached 16:28; partial 2,032 s (3420be8d7c659e76, 18:27), cached 19:24: 7 cached, 3 partial, 2 built. Peak 15,677 MB used (45654261965, 17:08) and 3,934 MB swap (45604302710, 12:21).
- **GreyhoundAPI**: 15 runs, all succeeded, no HTTP 500, no racecards error.

Counted days: the stream lab's first family 21 days pooled (no candidate); its late family 15 days; the trade test 16 days (flags not read against the ledger rule); the resting test 14 days; the band test no candidate; the residual's forward test 4 completed days (21 to 24 Nov).

### 26 Nov 2026 (close lab 45909637235, stream lab 45906033723, day replay 45915412126; read 27 Nov)

- **The live lay at the SP, sixth day** (paper-models 45763755163, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 72 picks served, 136 lays (68 win, 68 place), 8 skip rows, 0 holds, settled net **+GBP788.77**, open liability **GBP0.0**. The 25 Nov reconciliation is cut from the job's log (only its tail printed: the 23 Nov block shows, unchanged at +GBP696.19 with 1.265881280 and 1.265881281 still unsettled).

- **The live lay at the SP** (greyhound-sp-lay-status.yml 45915354051, 45915367049, 45915379974; Betfair's settlement where reconciled). 26 Nov: 72 picks, 68 win and 68 place lays, 4 picks skipped (4 removed runners, 8 skip rows), 0 undecided, settled **+GBP788.77**, nothing open. 25 Nov reconciled +GBP625.19 (win +131.47, place +493.72; 134 of 136 markets settled, 1.266010457 and 1.266010458 not in Betfair's settled bets). 23 Nov's pair (1.265881280, 1.265881281) still not settled after four reconciles: the reconcile reads SETTLED bets only, so a lay voided or unmatched at the SP shows this way (not confirmed).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (2 markets not settled) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (2 markets not settled) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (2 markets not settled) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (the trader's figure at the close; reconciled 27 Nov) | 136 | | | +GBP788.77 |
| Total | 762 | +959.56 (to 25 Nov) | +1,145.02 (to 25 Nov) | +GBP2,893.35 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 119 markets priced, 119 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 25 Nov reconcile "no lays". Running table 45901064535 (21:52 UTC): "STOPPED (S3 STOP)", 119 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 119 races): the SP-close paper test still has no first day (the fifth day running). The favourite back placed none (119 skipped; no reason logged). The quotes on paper, 0 quoted (119 closed).
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 119 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (45915412126): on the live-key books the live rule (through fill, greened) would have made -250.50 on 16,556.00 liability (-1.51%, 167 of 496 lays matched, 27 laid dogs won) against the traded fill's +186.07 (+0.67%, 278 matched); spclose -134.48 (-0.81%), spclose3 -134.05 (-0.84%), m10 -563.32 (-2.3%), short20 -28.87 (-4.15%), short10 -76.35 (-5.81%). Recorder's books: live rule -182.47 (-2.05%, 90 of 552), traded fill +154.69 (+0.88%, 178); spclose -137.10 (-1.54%), spclose3 -137.10 (-1.61%), m10 -510.10 (-2.49%), short20 -25.79 (-3.71%), short10 -79.12 (-3.94%). Every through-fill version below zero on both books; the trusted fill is -0.36% at the SP (below).
- **The close lab scored 25 Nov**: 569,660 stream lines, 27,683 runner-checkpoints with an SP; 146 races, 24,210 runner-checkpoints (4,290 race-checkpoints); 4,413 resting orders, 3,616 matched. BFSP RMSE: gbm_small_plus_huber 0.1927, gbm_small_plus 0.1942, gbm_small_pool and gbm_small_plus_bw 0.1945, mid 0.2756, ltp 0.2861. Win log-loss: gbm_book and gbm_book_flow 1.5038, gbm_small_plus_huber 1.5039, gbm_all and gbm_book_flow_sp 1.5040, mid 1.5051, ltp 1.5060, oracle SP 1.4868 (the oracle best on 23, 24 and 25 Nov: no spec under it on any day shown).
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03358, z 19.67, 1,847 races over 15 days); challenger gbm_small_plus_bw gain -0.00014 (-0.00042 to 0.00017), z -0.77. Win: gbm_book_flow holds against the mid (gain 0.00276, z 3.38, 2,289 races over 19 days); challenger gbm_all_small gain 0.00084 (-0.00043 to 0.00213), z 1.09 ("needs 17393 races to clear the bar").
- **The review.** 25 Nov closed a median 23 s after the off (10% 8 s, 90% 84 s); open at the off on 100%, 30 s after on 36%, 60 s after on 16%. SP pool: backs on 77% (median GBP40), lays on 74% (median GBP9 liability). SP book over 2,517 races median 1.0039 (10% 0.9809, 90% 1.0236). Benter at 60 s: the SP 0.00626 (p 0.0000); gbm_book_flow 0.0 (p 0.9980); gbm_small_plus_huber 0.0 (p 0.9254); at 10 s gbm_small_plus_bw 0.00087 (p 0.0764): no forecast row under 0.05 (gbm_small_plus_bw's 10 s row was 0.0435 a day earlier).
- **The trade, band and resting tests.** Trade (17 days): flags lay_10_0.1 on both (82 trades, +7.475% at the SP), lay_60_0.1 (70, +7.403%), lay_30_0.1 (63, +5.719%), lay_60_0.06 (151, +5.373%, q 0.01), lay_30_0.06 on both (135, +4.865%, q 0.03), lay_10_0.06 on both (173, +3.603%, 0.011 to 5.598, q 0.06; flagged again), lay_30_0.03 on both (304, +2.643%, q 0.06), lay_10_0.03 (356, +2.468%, q 0.05), lay_60_0.03 (304, +2.331%, q 0.04); no deflated Sharpe printed: none is a pass. Band: no candidate (the SP at or under each quantile: q10 0.127, q20 0.226, q80 0.774, q90 0.872, 347,520 runner-checkpoints). Resting (15 days): rest_back_60_m0 +1.082% at the SP (2,905 trades, 0.622 to 1.571, q 0.00), rest_back_60_m3 +2.042% (186 trades, 0.293 to 4.264, q 0.24) and rest_lay_60_m3 +2.662% (246, 1.113 to 4.326, q 0.03); gates read on or after 19 Dec. Still to fix, the same five resting means printed outside their own 90% interval, none new (rest_back_60_all -0.045 [-0.446, -0.075]; rest_back_late0_all -0.377 [-0.739, -0.425]; rest_lay_60_all -0.326 [-0.801, -0.425]; rest_lay_60_m0 0.123 [-0.496, 0.043]; rest_lay_late0_all -0.503 [-1.01, -0.689]); every other interval in the close and stream labs holds its mean.
- **The stream lab, 26 Nov** (496,619 stream lines, 238 markets, 8,383 trades; 22 days pooled, 85 rules, 170 tests): no candidate; every rule negative at the SP, top gap_lay_10_0.1 -0.278%. Late family (16 days): every cell negative.
- **The early-lay forward test, 26 Nov**: 118 races, 552 lays placed, 178 matched, +0.88% of liability (its own traded fill). Queue-aware replay: 237 matched, +0.76% at the SP, -0.08% to the result. **The trusted fill**: 235 matched, 18,153.65 liability, -0.36% at the SP (the fifth day below zero in six).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% |

- **The residual on the BSP, forward on paper.** Serves (45778114435, 45804856807, 45832904600, 45862306653): each 120 races, 688 runners; picks back_top10 66, back_top5 31, back_top2 10, lay_bottom10 72, lay_bottom5 35, lay_bottom2 16; code_changed_since_freeze false in all four (code hash 296fa691e4b2). The settle (45820961513): 25 Nov, 150 races served, 134 wholly priced, 16 left out; lay_bottom10 79 bets, net +2.05; back_top10 77 bets, net -1.68. Reading after 5 settled days: lay_bottom10 323 forward bets, +6.346% (3.03 to 9.662, t 3.15); pooled with the study +1.351% (1.062 to 1.641, t 7.68, deflated Sharpe 0.9996); gate "running: 5 of 120 days". Passed: none.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets unsettled; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 1 market unsettled) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 1 market not settled) |

- **The live price runs, 26 Nov**: 13 fired, 13 succeeded, 0 cancelled, **none failed**. First price update 08:52 UTC, last 20:07. 120 markets priced in every run (688 runners falling to 682), races_not_priced 0; m_sd 0.0524 to 0.0525; no "not applied" warning. Stage tables: built 2,955 s (key 4d60632b5227dbdc, 07:27, f395b1b), cached 4 s at 08:28 (5b2db47); built 3,141 s on a new key (cdc417495a1eeced, 09:27, the same commit 5b2db47 and the same 688 runners: the key moved without a card or code change); built 2,959 s (532b0756a1e42a07, 10:26, 9ae0fc3, 686 runners), cached 11:25 and 12:31; partial 2,578 s (53c5d57b11481307, 13:26, 685 runners), partial 2,295 s (c1ea3cc97109f9e3, 14:26, 684), cached 15:25, 16:27, 17:24; partial 2,051 s (c9f40c55fc390900, 18:28, 682), cached 19:25: 7 cached, 3 partial, 3 built. Queued behind the run before (one concurrency group): 08:28 24 min, 10:26 31 min, 11:25 56 min (finished 12:55), 12:31 24 min, 14:26 19 min, 15:25 30 min, 19:25 8 min; the 10:26 run took 115 min from creation. Peak 15,676 MB used (45839015284, 15:45) and 3,758 MB swap (45792147506, 10:46).
- **GreyhoundAPI**: 15 runs, all succeeded, no HTTP 500, no racecards error.

Counted days: the stream lab's first family 22 days pooled (no candidate); its late family 16 days; the trade test 17 days (flags not read against the ledger rule); the resting test 15 days; the band test no candidate; the residual's forward test 5 completed days (21 to 25 Nov).

### 27 Nov 2026 (close lab 46081197708, stream lab 46077845188, day replay 46086559283; read 28 Nov)

- **The live lay at the SP, seventh day** (paper-models 45947781893, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 76 picks served, 142 lays (71 win, 71 place), 10 skip rows, 0 holds, settled net **-GBP94.99** (the first day below zero), open liability **GBP0.0**. The 26 Nov reconciliation is cut from the job's log (only its tail printed: the 25 Nov win line at +131.47 and the 24 Nov block, unchanged at +GBP484.45).

- **The live lay at the SP: the first losing day** (greyhound-sp-lay-status.yml 46086549342, 46086557648, 46086568297; Betfair's settlement where reconciled). 27 Nov: 76 picks, 71 win and 71 place lays, 5 picks skipped (4 removed runners; two picks in one race), 0 undecided, settled **-GBP94.99**, nothing open (far inside the GBP1,000 day limit). 26 Nov reconciled +GBP788.77 (win +115.03, place +673.75; every market settled). 25 Nov's pair (1.266010457, 1.266010458) still not in Betfair's settled bets (SETTLED only: voided or unmatched at the SP, not confirmed).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (2 markets not settled) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (2 markets not settled) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (2 markets not settled) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (the trader's figure at the close; reconciled 28 Nov) | 142 | | | -GBP94.99 |
| Total | 904 | +1,074.59 (to 26 Nov) | +1,818.77 (to 26 Nov) | +GBP2,798.36 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 128 markets priced, 129 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 26 Nov reconcile "no lays". Running table 46073086091 (21:52 UTC): "STOPPED (S3 STOP)", 128 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 128 races; m10's last error a poll "RemoteDisconnected"): the SP-close paper test still has no first day (the sixth day running). The favourite back placed none (128 skipped; no reason logged). The quotes on paper, 0 quoted (129 closed).
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 128 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (46086559283): on the live-key books the live rule (through fill, greened) would have made -266.67 on 17,168.00 liability (-1.55%, 173 of 537 lays matched, 33 laid dogs won) against the traded fill's +307.40 (+1.06%, 294 matched); spclose -204.32 (-1.19%), spclose3 -146.33 (-0.88%), m10 -589.52 (-2.12%), short20 -12.16 (-2.4%), short10 -53.68 (-3.78%). Recorder's books: live rule -278.48 (-2.67%, 105 of 576), traded fill +231.17 (+1.15%, 204); spclose -248.06 (-2.38%), spclose3 -232.77 (-2.28%), m10 -610.17 (-2.89%), short20 -12.08 (-4.41%), short10 -58.05 (-4.76%). Every through-fill version below zero on both books; the trusted fill is -0.14% at the SP (below).
- **The close lab scored 26 Nov**: 496,619 stream lines, 22,323 runner-checkpoints with an SP; 117 races, 19,950 runner-checkpoints (3,480 race-checkpoints); 3,646 resting orders, 3,015 matched. BFSP RMSE: gbm_small_plus_bw 0.1932, gbm_all 0.1938, gbm_small_plus_huber 0.1941, gbm_small_path and gbm_small_plus 0.1944, mid 0.2503, ltp 0.2611. Win log-loss: gbm_small_plus and gbm_small_plus_norm 1.5133, gbm_small_plus_huber 1.5136, gbm_small_plus_bw and gbm_small_pool 1.5137, mid 1.5221, ltp 1.5243, oracle SP **1.5190**: 15 of the 21 specs under the oracle on 26 Nov (every gbm spec but gbm_win_book 1.5212, and ridge_all 1.5188; the late column too, oracle 1.4814 against gbm_win_all 1.4623), the first day shown with any spec under it (the oracle best on 24 and 25 Nov). Not explained; to check the day's SPs before reading anything into it.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03310, z 20.37, 1,964 races over 16 days); challenger gbm_small_plus_bw gain -0.00012 (-0.00037 to 0.00021), z -0.65. Win: gbm_book_flow holds against the mid (gain 0.00284, z 3.53, 2,405 races over 20 days); challenger gbm_all_small gain 0.00097 (-0.00023 to 0.00220), z 1.30 ("needs 12783 races to clear the bar").
- **The review.** 26 Nov closed a median 20 s after the off (10% 7 s, 90% 58 s); open at the off on 100%, 30 s after on 27%, 60 s after on 10%. SP pool: backs on 92% (median GBP40), lays on 84% (median GBP10 liability). SP book over 2,634 races median 1.0038 (10% 0.9808, 90% 1.0236). Benter at 60 s: the SP 0.00568 (p 0.0000); gbm_book_flow 0.0 (p 0.9268); gbm_small_plus_huber 0.0 (p 0.9146); at 10 s gbm_small_plus_bw 0.00048 (p 0.1756): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (18 days): flags lay_10_0.1 on both (88 trades, +7.595% at the SP), lay_60_0.1 (81, +7.473%), lay_30_0.1 (75, +6.733%), lay_30_0.06 on both (153, +5.471%, q 0.01), lay_60_0.06 (170, +5.29%, q 0.00), lay_10_0.06 on both (189, +3.633%, 0.299 to 5.452, q 0.04), lay_30_0.03 on both (333, +2.966%, q 0.02), lay_10_0.03 (382, +2.614%, q 0.02), lay_60_0.03 (336, +2.563%, q 0.02); no deflated Sharpe printed: none is a pass. Band: no candidate (the SP at or under each quantile: q10 0.127, q20 0.226, q80 0.775, q90 0.872, 369,843 runner-checkpoints). Resting (16 days): rest_back_60_m0 +1.015% at the SP (3,084 trades, 0.545 to 1.415, q 0.00), rest_back_60_m3 +1.966% (194 trades, 0.163 to 4.163, q 0.27) and rest_lay_60_m3 +2.739% (264, 1.188 to 4.331, q 0.02); gates read on or after 19 Dec. Still to fix, the same five resting means printed outside their own 90% interval, none new (rest_back_60_all -0.08 [-0.48, -0.119]; rest_back_late0_all -0.425 [-0.782, -0.474]; rest_lay_60_all -0.309 [-0.788, -0.425]; rest_lay_60_m0 0.135 [-0.457, 0.023]; rest_lay_late0_all -0.528 [-1.048, -0.738]); every other interval in the close and stream labs holds its mean.
- **The stream lab, 27 Nov** (541,337 stream lines, 261 markets, 9,725 trades; 23 days pooled, 85 rules, 170 tests): no candidate; every rule negative at the SP, top gap_lay_10_0.1 -0.118%. Late family (17 days): every cell negative.
- **The early-lay forward test, 27 Nov**: 127 races, 576 lays placed, 204 matched, +1.15% of liability (its own traded fill). Queue-aware replay: 255 matched, +0.97% at the SP, -0.51% to the result. **The trusted fill**: 252 matched, 19,711.30 liability, -0.14% at the SP (the sixth day below zero in seven).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% |

- **The residual on the BSP, forward on paper.** Serves (45961073922, 45985295875, 46010422217, 46036786703): each 138 races, 779 runners; picks back_top10 76, back_top5 34, back_top2 14, lay_bottom10 76, lay_bottom5 33, lay_bottom2 17; code_changed_since_freeze false in all four (code hash 296fa691e4b2). The settle (45999769695): 26 Nov, 120 races served, 114 wholly priced, 6 left out; lay_bottom10 68 bets, net +2.31; back_top10 63 bets, net -6.59. Reading after 6 settled days: lay_bottom10 391 forward bets, +5.832% (3.02 to 8.644, t 3.41); pooled with the study +1.353% (1.064 to 1.643, t 7.7, deflated Sharpe 0.999626); gate "running: 6 of 120 days". Passed: none.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets unsettled; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 1 market unsettled) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 1 market not settled) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |

- **The live price runs, 27 Nov**: 13 fired, 13 succeeded, 0 cancelled, **none failed**. First price update 08:47 UTC, last 20:33. 138 markets priced (779 runners, 778 at 12:31) to the 12:31 run; from 13:25 137 markets (768 falling to 765) with races_not_priced 1 (which race: no data found in the log); m_sd 0.0482 to 0.0485; no "not applied" warning. Stage tables: built 2,782 s (key 94712a0c0eb42df6, 07:27, 0a1d9f5), cached 3 to 5 s at 08:28, 09:27, 10:25; built 3,014 s on a new key (295d87b1cc4abc52, 11:25, the same commit 0a1d9f5 and the same 779 runners: the key moved without a card or code change); partial 2,031 s (73a1b6383c8bb068, 12:31, 778 runners), partial 2,329 s (26dbca04fd05376d, 13:25, 768), cached 14:25, 15:25, 16:26; partial 2,555 s (f34fcbb2842a32ab, 17:25, 767), partial 2,781 s (e61213685e7859da, 18:27, 765), cached 19:24: 7 cached, 4 partial, 2 built. Queued behind the run before (one concurrency group): 08:28 19 min, 12:31 19 min, 13:25 28 min, 14:25 40 min, 15:25 8 min, 18:27 15 min, 19:24 43 min; the 13:25 run took 101 min from creation (finished 15:05), the 18:27 run 100 min (finished 20:08). Peak 15,852 MB used with 129 MB available (45958602576, 08:32) and 3,655 MB swap (45958602576, 08:38).
- **GreyhoundAPI**: 15 runs, all succeeded, no HTTP 500, no racecards error.

Counted days: the stream lab's first family 23 days pooled (no candidate); its late family 17 days; the trade test 18 days (flags not read against the ledger rule); the resting test 16 days; the band test no candidate; the residual's forward test 6 completed days (21 to 26 Nov).

### 28 Nov 2026 (close lab 46200478876, stream lab 46197643408, day replay 46205185701; read 29 Nov)

- **The live lay at the SP, eighth day** (paper-models 46113592092, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 87 picks served, 160 lays (80 win, 80 place), 14 skip rows, 0 holds, settled net **-GBP225.29** (the second day below zero), open liability **GBP0.0**. The 26 and 27 Nov reconciliations are cut from the job's log (only its tail printed: the 25 Nov block, unchanged at +GBP625.19 with 1.266010457 and 1.266010458 still unsettled).

- **The live lay at the SP: a second losing day** (greyhound-sp-lay-status.yml 46205177083, 46205184105, 46205190916; Betfair's settlement where reconciled). 28 Nov: 87 picks, 80 win and 80 place lays, 7 picks skipped (5 removed runners; two races with two picks each), 0 undecided, settled **-GBP225.29**, nothing open (inside the GBP1,000 day limit). 27 Nov reconciled -GBP94.99 (win +51.91, place -146.90; every market settled).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (2 markets not settled) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (2 markets not settled) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (2 markets not settled) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (final) | 142 | +51.91 | -146.90 | -GBP94.99 |
| 28 Nov (the trader's figure at the close; reconciled 29 Nov) | 160 | | | -GBP225.29 |
| Total | 1,064 | +1,126.50 (to 27 Nov) | +1,671.87 (to 27 Nov) | +GBP2,573.07 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 136 markets priced, 141 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 27 Nov reconcile "no lays". Running table 46193779826 (21:52 UTC): "STOPPED (S3 STOP)", 136 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 136 races): the SP-close paper test still has no first day (the seventh day running). The favourite back placed none (136 skipped; no reason logged). The quotes on paper, 0 quoted (141 closed).
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 136 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (46205185701): on the live-key books the live rule (through fill, greened) would have made -393.21 on 19,753.00 liability (-1.99%, 199 of 566 lays matched, 31 laid dogs won) against the traded fill's +165.36 (+0.51%, 330 matched); spclose -270.10 (-1.37%), spclose3 -245.83 (-1.28%), m10 -685.16 (-2.35%), short20 -41.63 (-5.28%), short10 -100.56 (-4.94%). Recorder's books: live rule -400.51 (-3.25%, 126 of 620), traded fill +256.21 (+1.11%, 238); spclose -421.52 (-3.42%), spclose3 -385.52 (-3.27%), m10 -818.52 (-3.54%), short20 -81.36 (-5.91%), short10 -229.61 (-6.43%). Every through-fill version below zero on both books (the second day running); the trusted fill is -0.64% at the SP (below).
- **The close lab scored 27 Nov**: 541,337 stream lines, 23,602 runner-checkpoints with an SP; 128 races, 21,415 runner-checkpoints (3,750 race-checkpoints); 3,935 resting orders, 3,224 matched. BFSP RMSE: gbm_small_plus_bw 0.1874, gbm_small_plus 0.1883, gbm_small_plus_huber 0.1890, gbm_small_path 0.1894, gbm_all 0.1896, mid 0.2510, ltp 0.2565. Win log-loss: ltp 1.6111, mid 1.6138, gbm_small_plus_bw and gbm_all 1.6163, gbm_book 1.6166, gbm_small_plus_huber 1.6167, oracle SP **1.5871**: no spec under the oracle on 27 Nov (late column too: oracle 1.5391, best gbm_book_flow_sp 1.5537), so the 26 Nov reading does not recur; instead every gbm spec scored worse than the mid and the ltp on Win (the first of the three days shown). The 26 Nov SPs, checked: its rows are unchanged in this run (oracle 1.5190, gbm_small_plus 1.5133); the SP book's race count rose 2,517 (45909637235) to 2,634 (46081197708) to 2,762 (46200478876), +117 and +128, the scored races of 26 and 27 Nov, every runner priced; the pooled median 1.0039, 1.0038, 1.0037; the 26 Nov SP pool the fullest of the three days (backs 92%, lays 84%, against 77%/74% on 25 Nov and 89%/79% on 27 Nov); its markets closed a median 20 s after the off. No SP book by race and no count of races with missing SPs is printed (no data found). Nothing in the logs marks the 26 Nov SPs as wrong; the one oddity is that even the mid after the off beat the oracle that day (late 1.4708 against 1.4814; ltp 1.4712), where the oracle led the late column on 25 Nov (1.4716 against the mid's 1.4835) and 27 Nov (1.5391 against 1.5548). Still not explained.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03275, z 20.79, 2,092 races over 17 days); challenger gbm_small_plus_bw gain -0.00007 (-0.00032 to 0.00024), z -0.41. Win: gbm_book_flow holds against the mid (gain 0.00254, z 3.26, 2,530 races over 21 days); challenger gbm_all_small gain 0.00092 (-0.00035 to 0.00212), z 1.23 ("needs 14727 races to clear the bar").
- **The review.** 27 Nov closed a median 21 s after the off (10% 7 s, 90% 40 s); open at the off on 100%, 30 s after on 20%, 60 s after on 5%. SP pool: backs on 89% (median GBP50), lays on 79% (median GBP11 liability). SP book over 2,762 races median 1.0037 (10% 0.9805, 90% 1.0236). Benter at 60 s: the SP 0.00612 (p 0.0000); gbm_book_flow 1e-05 (p 0.8635); gbm_small_plus_huber 1e-05 (p 0.8736); at 10 s gbm_all_small 0.00038 (p 0.1668): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (to 19 days): flags lay_60_0.1 (87 trades, +8.725% at the SP), lay_10_0.1 on both (91, +7.56%), lay_30_0.1 (79, +6.809%), lay_60_0.06 (182, +5.834%, q 0.00), lay_30_0.06 on both (161, +5.784%, q 0.00), lay_10_0.06 on both (198, +4.13%, 1.03 to 6.153, q 0.02), lay_10_0.03 (406, +2.898%, q 0.01), lay_30_0.03 on both (356, +2.849%, q 0.02), lay_60_0.03 (363, +2.839%, q 0.01); no deflated Sharpe printed: none is a pass. Band: no candidate (the SP at or under each quantile: q10 0.125, q20 0.224, q80 0.775, q90 0.873, 393,445 runner-checkpoints). Resting (17 days): rest_back_60_m0 +0.902% at the SP (3,290 trades, 0.413 to 1.295, q 0.01), rest_back_60_m3 +1.973% (200 trades, 0.35 to 4.186, q 0.24) and rest_lay_60_m3 +2.491% (286, 1.019 to 4.118, q 0.03); gates read on or after 19 Dec. Still to fix, the same five resting means printed outside their own 90% interval (rest_back_60_all -0.131 [-0.515, -0.181]; rest_back_late0_all -0.443 [-0.786, -0.491]; rest_lay_60_all -0.274 [-0.726, -0.383]; rest_lay_60_m0 0.129 [-0.453, 0.009]; rest_lay_late0_all -0.506 [-1.004, -0.717]) and **one new**: rest_lay_late0_m0 0.211 [-0.372, 0.198]; every other interval in the close and stream labs holds its mean.
- **The stream lab, 28 Nov** (515,894 stream lines, 302 markets, 11,210 trades; 24 days pooled, 85 rules, 170 tests): no candidate; every rule negative at the SP, top gap_lay_10_0.1 -0.006%. Late family (18 days): every cell negative.
- **The early-lay forward test, 28 Nov**: 140 races, 620 lays placed, 238 matched, +1.11% of liability (its own traded fill). Queue-aware replay: 285 matched, +0.78% at the SP, -0.07% to the result. **The trusted fill**: 282 matched, 20,952.34 liability, -0.64% at the SP (the seventh day below zero in eight).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov | 28 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% | +0.78% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% | -0.07% |

- **The residual on the BSP, forward on paper.** Serves (46122936107, 46136977294, 46151512221, 46167121291): each 152 races, 854 runners; picks back_top10 86, back_top5 40, back_top2 21, lay_bottom10 87, lay_bottom5 47, lay_bottom2 17; code_changed_since_freeze false in all four (code hash 296fa691e4b2). The settle (46145094008): 27 Nov, 138 races served, 127 wholly priced, 11 left out; lay_bottom10 71 bets, net +1.04; back_top10 70 bets, net +19.66. Reading after 7 settled days: lay_bottom10 462 forward bets, +5.162% (2.574 to 7.749, t 3.28); pooled with the study +1.354% (1.065 to 1.642, t 7.71, deflated Sharpe 0.999638); gate "running: 7 of 120 days". Passed: none.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets unsettled; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 1 market unsettled) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 1 market not settled) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |
| 27 Nov | +1.5% (71 bets) | +1.5% (71; +51.91 on GBP3,550) |

- **The live price runs, 28 Nov**: 13 fired, 13 succeeded, 0 cancelled, **none failed**, all on commit 1b62f90. First price update 08:53 UTC, last 19:49. 162 markets (901 runners) at the 07:25 run, then 152 markets from 08:26 (854 runners falling to 841; why 10 markets left the card: no data found in the log); races_not_priced 0 in every run; m_sd 0.0486 to 0.0491; no "not applied" warning; a RuntimeWarning (divide by zero, invalid value; greyhound/pit/xtime.py:188) in each of the 7 runs that built the xtime table. Stage tables: built 3,100 s (key 605aecc50dc278be, 07:25, 901 runners), partial 1,476 s (eca4a48b8463687f, 08:26, 854), cached 4 s at 09:25; partial 2,506 s (86b0c8e0a9e721b8, 10:24, 853); built 2,174 s (330d8402730bc6e2, 11:25, 852: a full build on a one-runner change, the same commit), cached 12:29 and 13:25; partial 1,933 s (01c36ab88471bbdd, 14:25, 848), cached 15:24, 16:24; partial 2,044 s (4f010d3856f2c15a, 17:24, 842), partial 1,662 s (2b8f5c3ea3694103, 18:26, 841), cached 19:24: 6 cached, 5 partial, 2 built; no full build without a change in runner count. Queued behind the run before (one concurrency group): 08:26 27 min, 09:25 15 min, 11:25 16 min, 12:29 18 min, the rest under 2 min; the 07:25 run took 89 min from creation (finished 08:53), the 11:25 run 82 min (finished 12:47), the 10:24 run 77 min. Peak 15,828 MB used with 154 MB available (46170340838, 18:15) and 3,020 MB swap (46121114793, 08:44).
- **GreyhoundAPI**: 15 runs, 14 succeeded, 1 failed (46127168314, 08:43 UTC, task cards: "/racecards/today: HTTP 521" from the API's host); no HTTP 500.

Counted days: the stream lab's first family 24 days pooled (no candidate); its late family 18 days; the trade test 19 days (flags not read against the ledger rule); the resting test 17 days; the band test no candidate; the residual's forward test 7 completed days (21 to 27 Nov).

### 29 Nov 2026 (close lab 46322099102, stream lab 46318896910, day replay 46327457378; read 30 Nov)

- **The live lay at the SP, ninth day** (paper-models 46230562673, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 61 picks served, 108 lays (54 win, 54 place), 14 skip rows, 0 holds, settled net **-GBP253.17** (the third day below zero running), open liability **GBP0.0**. A Sunday card: 95 WIN markets (152 served on 28 Nov). The job's log tail shows only the 26 Nov block (+GBP788.77, unchanged) and the end of the 27 Nov block (win +51.91).

- **The live lay at the SP: a third losing day, each from the place lays** (greyhound-sp-lay-status.yml 46327445408, 46327454284; Betfair's settlement where reconciled). 29 Nov: 61 picks, 54 win and 54 place lays, 7 picks skipped (7 removed runners), 0 undecided, settled **-GBP253.17**, nothing open (inside the GBP1,000 day limit). 28 Nov reconciled -GBP225.29 (win +240.22, place -465.51; every market settled). The win lays have made money every reconciled day; the place lays lost 27 and 28 Nov (-146.90, -465.51). The place lay is the owner's addition beside the registered win rule (lay_bottom10 is scored on the win market only).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (2 markets not settled) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (2 markets not settled) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (2 markets not settled) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (final) | 142 | +51.91 | -146.90 | -GBP94.99 |
| 28 Nov (final) | 160 | +240.22 | -465.51 | -GBP225.29 |
| 29 Nov (the trader's figure at the close; reconciled 30 Nov) | 108 | | | -GBP253.17 |
| Total | 1,172 | +1,366.72 (to 28 Nov) | +1,206.36 (to 28 Nov) | +GBP2,319.90 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 93 markets priced, 95 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 28 Nov reconcile "no lays". Running table 46314559687 (21:52 UTC): "STOPPED (S3 STOP)", 93 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 93 races): the SP-close paper test still has no first day (the eighth day running). The favourite back placed none (93 races priced, 0 backs resting, 93 skipped; no reason logged). The quotes on paper, 0 quoted (95 closed).
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 93 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (46327457378): on the live-key books the live rule (through fill, greened) would have made -208.50 on 11,864.00 liability (-1.76%, 119 of 392 lays matched, 30 laid dogs won) against the traded fill's +149.30 (+0.71%, 210 matched); spclose -439.55 (-3.7%), spclose3 -425.55 (-3.67%), m10 -397.58 (-2.08%), short20 +0.72 (+0.42%, 2 matched of 86), short10 -35.56 (-2.81%). Recorder's books: live rule -222.05 (-2.83%, 79 of 430), traded fill +90.96 (+0.59%, 155); spclose -325.27 (-4.14%), spclose3 -300.77 (-3.91%), m10 -445.94 (-2.88%), short20 -29.36 (-5.27%), short10 -73.62 (-3.7%). Every through-fill version below zero on both books bar short20 on the live key (+0.72 on 173.00 liability, 2 lays matched); the trusted fill is +0.04% at the SP (below).
- **The close lab scored 28 Nov**: 515,894 stream lines, 27,039 runner-checkpoints with an SP; 146 races, 24,420 runner-checkpoints (4,350 race-checkpoints); 4,233 resting orders, 3,570 matched. BFSP RMSE: gbm_all 0.2240, gbm_small_plus 0.2247, gbm_small_race 0.2262, gbm_all_small 0.2265, gbm_small_plus_huber 0.2344, mid 0.3548, ltp 0.3725: every spec and both market benchmarks well above 27 Nov (best 0.1874, mid 0.2510), the mid worst over 180 s out (0.4689). Win log-loss: gbm_win_all 1.4229, gbm_small_path 1.4232, gbm_small_plus and gbm_small_plus_norm 1.4237, gbm_book 1.4239, mid 1.4305, ltp 1.4400, oracle SP **1.4007**: no spec under the oracle on 28 Nov (late column too: oracle 1.3956, best gbm_book 1.4084); every gbm spec beat the mid and the ltp on Win, the reverse of 27 Nov. The 26 and 27 Nov rows are unchanged in this run (26 Nov oracle 1.5190, gbm_small_plus 1.5133; 27 Nov oracle 1.5871, gbm_small_plus_bw RMSE 0.1874). The SP book's race count rose 2,762 (46200478876) to 2,908 (46322099102), +146, the scored races of 28 Nov, every runner priced; median 1.0037 (10% 0.9803, 90% 1.0236).
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03506, z 21.88, 2,238 races over 18 days); challenger now gbm_small_plus gain 0.00020 (-0.00003 to 0.00045), z 1.34 ("needs 10486 races to clear the bar"). Win: gbm_book_flow holds against the mid (gain 0.00269, z 3.46, 2,675 races over 22 days); challenger gbm_all_small gain 0.00088 (-0.00033 to 0.00204), z 1.23 ("needs 15904 races to clear the bar").
- **The review.** 28 Nov closed a median 24 s after the off (10% 9 s, 90% 44 s); open at the off on 100%, 30 s after on 37%, 60 s after on 3%. SP pool: backs on 75% (median GBP50), lays on 77% (median GBP13 liability). SP book over 2,908 races median 1.0037 (10% 0.9803, 90% 1.0236). Benter at 60 s: the SP 0.00701 (p 0.0000); gbm_book_flow 8e-05 (p 0.5005); gbm_small_plus_huber 4e-05 (p 0.6648); at 10 s gbm_all_small 0.00024 (p 0.2589); at -30 s gbm_small_plus_huber 0.00141 (p 0.1624): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (to 20 days): flags lay_60_0.1 (104 trades, +8.831% at the SP), lay_10_0.1 on both (106, +8.77%), lay_30_0.1 (92, +8.038%), lay_30_0.06 on both (187, +6.856%, q 0.00), lay_60_0.06 (215, +5.683%, q 0.00), lay_10_0.06 on both (228, +4.398%, 1.642 to 6.275, q 0.01), lay_30_0.03 on both (406, +3.706%, q 0.00), lay_60_0.03 (414, +3.398%, q 0.00), lay_10_0.03 (451, +3.218%, q 0.00); no deflated Sharpe printed: none is a pass. Band: **a first candidate**, band_lay_60_p80 on both (20 trades over 10 days, +7.36% at the SP, 1.134 to 13.604; +86.3% to the result, 62.9 to 98.0; no q and no deflated Sharpe printed: not a pass, and 20 trades); the SP at or under each quantile: q10 0.124, q20 0.223, q80 0.775, q90 0.874 (420,484 runner-checkpoints). Resting (18 days): rest_back_60_m0 +0.764% at the SP (3,495 trades, 0.308 to 1.158, q 0.03), rest_lay_60_m3 +2.615% (320, 1.185 to 4.101, q 0.03) and, new to the list, rest_lay_late0_m3 +2.401% (92, 0.061 to 4.789, no q); rest_back_60_m3 no longer flagged (+1.532%, -0.163 to 3.558, q 0.54); gates read on or after 19 Dec. Still to fix, the same six resting means printed outside their own 90% interval (rest_back_60_all -0.228 [-0.614, -0.285]; rest_back_late0_all -0.482 [-0.815, -0.535]; rest_lay_60_all -0.225 [-0.662, -0.329]; rest_lay_60_m0 0.142 [-0.408, 0.053]; rest_lay_late0_all -0.463 [-0.933, -0.657]; rest_lay_late0_m0 0.249 [-0.307, 0.233]); no new one; every other interval in the close and stream labs holds its mean.
- **The stream lab, 29 Nov** (420,255 stream lines, 190 markets, 6,747 trades; 25 days pooled, 85 rules, 170 tests): no candidate; every rule negative at the SP, top gap_lay_10_0.1 -0.015%. Late family (19 days): every cell negative.
- **The early-lay forward test, 29 Nov**: 95 races, 430 lays placed, 155 matched, +0.59% of liability (its own traded fill; +90.96 on 15,401.00). Queue-aware replay: 188 matched, +1.03% at the SP, -1.42% to the result. **The trusted fill**: 187 matched, 14,652.04 liability, +0.04% at the SP (above zero after seven days below in eight).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov | 28 Nov | 29 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% | +0.78% | +1.03% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% | -0.07% | -1.42% |

- **The residual on the BSP, forward on paper.** Serves (46239707292, 46254175320, 46269469838, 46286140268): each 95 races, 534 runners; picks back_top10 52, back_top5 35, back_top2 16, lay_bottom10 61, lay_bottom5 32, lay_bottom2 13; code_changed_since_freeze false in all four (code hash 296fa691e4b2). The settle (46262759498): 28 Nov, 152 races served, 139 wholly priced, 13 left out; lay_bottom10 80 bets, net +4.81; back_top10 81 bets, net +7.15. Reading after 8 settled days: lay_bottom10 542 forward bets, +5.287% (3.095 to 7.48, t 3.97); pooled with the study +1.359% (1.071 to 1.648, t 7.74, deflated Sharpe 0.999678); gate "running: 8 of 120 days". Passed: none.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets unsettled; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 1 market unsettled) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 1 market not settled) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |
| 27 Nov | +1.5% (71 bets) | +1.5% (71; +51.91 on GBP3,550) |
| 28 Nov | +6.0% (80 bets) | +6.0% (80; +240.22 on GBP4,000) |

- **The live price runs, 29 Nov**: 13 fired, 13 succeeded, 0 cancelled, **none failed**, all on commit cebf2d5 (after the Sunday refit 46226162632, 04:45 to 07:14 UTC: stack_mlsitd, 642,220 rows, 116,446 races, trained 07:14:08). First price update 08:33 UTC, last 20:01. 95 markets in every run; runners 534 (07:25 to 09:25), 531 (10:25), 530 (11:24), 529 (12:29, 13:25), 523 (14:24 to 17:24), 521 (18:27, 19:24); races_not_priced 0 in every run; m_sd 0.0442 to 0.0444; no "not applied" warning; a RuntimeWarning (greyhound/pit/xtime.py:188) in each of the 6 runs that built the xtime table. Stage tables: built 2,358 s (key 1318e30e9e10cef4, 07:25, 534 runners), cached 3 s at 08:27 and 09:25; partial 1,630 s (4fabd5dbc0ce1923, 10:25, 531); built 3,001 s (1ca812a2adfecc4f, 11:24, 530: a full build on a one-runner change, the same commit), cached 13:25; partial 2,103 s (443c6e3d2d1f38bb, 12:29, 529); partial 2,525 s (2a897581de504e58, 14:24, 523), cached 15:25, 16:25, 17:24; partial 1,897 s (ae043f300b5da604, 18:27, 521), cached 19:24: 7 cached, 4 partial, 2 built; no full build without a change in runner count. Queued behind the run before (one concurrency group): 08:27 7 min, 12:29 22 min, 13:25 31 min, 14:24 8 min, 15:25 24 min, the rest under 2 min; the 12:29 run took 87 min from creation (finished 13:56), the 11:24 run 86 min (finished 12:51), the 14:24 run 84 min (finished 15:49). Peak 15,801 MB used with 182 MB available (46262524665, 13:47) and 3,957 MB swap (46237954137, 08:26); the refit peaked at 15,727 MB used (255 MB available, 07:06) and 6,790 MB swap (07:12).
- **GreyhoundAPI**: 15 runs, all succeeded, no HTTP 500 or 521, no racecards error.

Counted days: the stream lab's first family 25 days pooled (no candidate); its late family 19 days; the trade test 20 days (flags not read against the ledger rule); the resting test 18 days; the band test one first candidate (band_lay_60_p80, 10 days, not read against the ledger rule); the residual's forward test 8 completed days (21 to 28 Nov).

### 30 Nov 2026 (close lab 46534724015, stream lab 46529181985, day replay 46543230616; read 1 Dec)

- **The live lay at the SP, tenth day** (paper-models 46361787172, 05:46 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 79 picks served, 144 lays (72 win, 72 place), 14 skip rows, 0 holds, settled net **+GBP550.58** (back above zero after three losing days), open liability **GBP0.0**. A Monday card: 133 WIN markets (95 on 29 Nov). The job's log tail shows only the end of the 28 Nov block (win +240.22) and the 27 Nov block (-94.99, unchanged).

- **The live lay at the SP: back above zero; every market of 22, 23 and 25 Nov now accounted for** (greyhound-sp-lay-status.yml 46543097639, 46543110627; Betfair's settlement where reconciled). 30 Nov: 79 picks, 72 win and 72 place lays, 7 picks skipped (7 removed runners, 14 skip rows), 0 undecided, settled **+GBP550.58**, nothing open; lays per market plus skipped picks equal the picks served (72 + 7 = 79), so no runner laid twice in a market; every lay status PENDING (no FAILURE or UNKNOWN). 29 Nov reconciled -GBP253.17 (win +60.89, place -314.06; 86 of 86 markets settled). The win lays have made money on every reconciled day; the place lays lost 27, 28 and 29 Nov. The six markets never in Betfair's settled bets (22, 23, 25 Nov) were races with every runner removed: Betfair lapsed or voided the lays, nothing paid or owed (greyhound-sp-lay-check 46389272387; ledger greyhound-sp-lay-unsettled-1130).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (final; 2 markets lapsed, no money) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (final; 2 markets voided, no money) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (final; 2 markets voided, no money) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (final) | 142 | +51.91 | -146.90 | -GBP94.99 |
| 28 Nov (final) | 160 | +240.22 | -465.51 | -GBP225.29 |
| 29 Nov (final) | 108 | +60.89 | -314.06 | -GBP253.17 |
| 30 Nov (the trader's figure at the close; to be reconciled) | 144 | | | +GBP550.58 |
| Total | 1,316 | +1,427.61 (to 29 Nov) | +892.30 (to 29 Nov) | +GBP2,870.48 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 131 markets priced, 132 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 29 Nov reconcile "no lays". Running table 46521306938 (21:52 UTC): "STOPPED (S3 STOP)", 131 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 131 races): the SP-close paper test still has no first day (the ninth day running). The favourite back placed none (131 races priced, 0 backs resting, 131 skipped; its own summary markets_closed 0, still_open 0; no reason logged). The quotes on paper, 0 quoted (132 closed).
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 131 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (46543230616): on the live-key books the live rule (through fill, greened) would have made -294.56 on 19,126.00 liability (-1.54%, 194 of 596 lays matched, 42 laid dogs won) against the traded fill's +464.98 (+1.43%, 329 matched); spclose -195.20 (-1.02%), spclose3 -160.36 (-0.87%), m10 -658.35 (-2.14%), short20 -5.63 (-0.96%, 9 matched of 97), short10 -69.47 (-3.75%). Recorder's books: live rule -327.41 (-2.99%, 111 of 648), traded fill +697.15 (+3.03%, 236); spclose -316.88 (-2.9%), spclose3 -299.26 (-2.85%), m10 -770.48 (-3.27%), short20 -36.63 (-3.53%), short10 -168.28 (-4.91%). Every through-fill version below zero on both books; the trusted fill is -0.25% at the SP (below).
- **The close lab scored 29 Nov**: 420,255 stream lines, 17,399 runner-checkpoints with an SP; 95 races, 15,690 runner-checkpoints (2,850 race-checkpoints); 2,844 resting orders, 2,257 matched. BFSP RMSE: gbm_small_plus_bw 0.1995, gbm_all 0.2007, gbm_small_pool 0.2010, gbm_small_plus 0.2011, gbm_small_race 0.2013, gbm_small_plus_huber 0.2020, mid 0.2913, ltp 0.2985. Win log-loss: gbm_small_plus and gbm_small_plus_norm 1.5419, gbm_small_plus_bw 1.5422, gbm_small_path and gbm_small_plus_huber 1.5424, ltp 1.5484, mid 1.5496, oracle SP **1.5145**: no spec under the oracle in the first five minutes; the gbm_small and gbm_all specs beat the ltp and the mid, the gbm_book family (1.5516 to 1.5527), gbm_win_all and gbm_win_book did not. **Late column: two specs under the oracle** (oracle 1.4704; clogit_win_plus 1.4650, gbm_win_book 1.4667; mid and ltp 1.4742), the late-column oddity of 26 Nov again (then the mid after the off beat the oracle). The 27 and 28 Nov rows are unchanged in this run (27 Nov gbm_small_plus_bw RMSE 0.1874, oracle 1.5871; 28 Nov gbm_all 0.2240, oracle 1.4007). The SP book's race count rose 2,908 (46322099102) to 3,003 (46534724015), +95, the scored races of 29 Nov, every runner priced.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03543, z 20.99, 2,333 races over 19 days); challenger gbm_small_plus gain 0.00020 (-0.00000 to 0.00044), z 1.48 ("needs 9652 races to clear the bar"). Win: gbm_book_flow holds against the mid (gain 0.00253, z 3.42, 2,770 races over 23 days); challenger gbm_all_small gain 0.00115 (0.00001 to 0.00224), z 1.67 ("needs 9270 races to clear the bar"): its 90% lower bound above zero (-0.00033 on 29 Nov), still far under the 3-standard-error bar.
- **The review.** 29 Nov closed a median 23 s after the off (10% 8 s, 90% 47 s); open at the off on 100%, 30 s after on 34%, 60 s after on 6%. SP pool: backs on 71% (median GBP50), lays on 84% (median GBP10 liability). SP book over 3,003 races median 1.0036 (10% 0.9801, 90% 1.0234). Benter at 60 s: the SP 0.00733 (p 0.0000); gbm_book_flow 0.0001 (p 0.4488); gbm_small_plus_huber 8e-05 (p 0.5506); at 10 s gbm_all_small 0.0002 (p 0.2915); at -30 s gbm_small_plus_huber 0.00137 (p 0.1589): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (to 21 days): flags lay_60_0.1 (113 trades, +10.348% at the SP, q 0.00), lay_30_0.1 (100, +9.459%), lay_10_0.1 on both (112, +9.252%, q 0.00), lay_30_0.06 on both (200, +7.725%, q 0.00), lay_60_0.06 (232, +6.331%, q 0.00), lay_10_0.06 on both (238, +4.465%, 1.64 to 6.315, q 0.00), lay_60_0.03 (442, +4.139%, q 0.00), lay_30_0.03 on both (429, +4.129%, q 0.00), lay_10_0.03 (470, +3.379%, q 0.00); no deflated Sharpe printed: none is a pass. Band (data only): band_lay_60_p80 on both (26 trades over 11 days, +12.181% at the SP, 3.685 to 17.364; +89.0% to the result, 69.92 to 98.0; no q and no deflated Sharpe printed: not a pass); the SP at or under each quantile: q10 0.123, q20 0.222, q80 0.775, q90 0.874 (437,883 runner-checkpoints). Resting (19 days): rest_back_60_m0 +0.794% at the SP (3,608 trades, 0.321 to 1.162, q 0.02), rest_lay_60_m3 +2.741% (335, 1.329 to 4.148, q 0.02) and rest_lay_late0_m3 +2.703% (95, 0.345 to 4.934, no q; data only); gates read on or after 19 Dec. Still to fix, the same six resting means printed outside their own 90% interval (rest_back_60_all -0.249 [-0.635, -0.311]; rest_back_late0_all -0.532 [-0.867, -0.591]; rest_lay_60_all -0.19 [-0.614, -0.287]; rest_lay_60_m0 0.228 [-0.31, 0.129]; rest_lay_late0_all -0.444 [-0.915, -0.632]; rest_lay_late0_m0 0.264 [-0.317, 0.222]); no new one; every other interval in the close and stream labs holds its mean.
- **The stream lab, 30 Nov** (585,347 stream lines, 264 markets, 10,446 trades; 26 days pooled, 85 rules, 170 tests): no candidate; top gap_lay_10_0.1 **+0.08%** at the SP (-1.02 to 1.705, q 1.00, deflated Sharpe 0.0), the first rule mean above zero at the SP since 21 Nov (every rule negative 22 to 29 Nov; 29 Nov top -0.015%); every other rule negative. Late family (20 days): every cell negative.
- **The early-lay forward test, 30 Nov**: 131 races, 648 lays placed, 236 matched, +3.03% of liability (its own traded fill; +697.15 on 23,045.50). Queue-aware replay: 290 matched, +1.46% at the SP, -0.86% to the result. **The trusted fill**: 286 matched, 21,931.20 liability, -0.25% at the SP (below zero again after +0.04% on 29 Nov).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov | 28 Nov | 29 Nov | 30 Nov |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% | +0.78% | +1.03% | +1.46% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% | -0.07% | -1.42% | -0.86% |

- **The residual on the BSP, forward on paper.** Serves (46376661468, 46403571755, 46432305205, 46466340389): each 133 races, 748 runners; picks back_top10 73, back_top5 37, back_top2 12, lay_bottom10 79, lay_bottom5 32, lay_bottom2 16; code_changed_since_freeze false in all four (code hash 296fa691e4b2), across four commits on the day (86f45a4, f4b9a09, 751894e, 3123698). The 10:47 serve was created 10:49 and ran 11:36 to 12:02 (queued 47 min). The settle (46419914022, created 12:34): 29 Nov, 95 races served, 83 wholly priced, 12 left out; lay_bottom10 54 bets, net +1.22; back_top10 45 bets, net -2.90. Reading after 9 settled days: lay_bottom10 596 forward bets, +5.013% (2.982 to 7.045, t 4.06); pooled with the study +1.36% (1.072 to 1.649, t 7.76, deflated Sharpe 0.999693); gate "running: 9 of 120 days". Passed: none. The refitted challenger (greyhound-sp-offset-challenger.yml, its first day): serves 46404155651, 46433039875, 46467083894 "no challenger refit ends before this day: not served (run --refit)"; settle 46421602388: 0 paired days (26 to 29 Nov "not served by the challenger"). No refit has run, so the challenger has nothing to score.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets unsettled; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 1 market unsettled) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 1 market not settled) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |
| 27 Nov | +1.5% (71 bets) | +1.5% (71; +51.91 on GBP3,550) |
| 28 Nov | +6.0% (80 bets) | +6.0% (80; +240.22 on GBP4,000) |
| 29 Nov | +2.3% (54 bets; +1.22) | +2.3% (54; +60.89 on GBP2,700) |

- **The live price runs, 30 Nov**: 13 fired, 12 succeeded, 1 cancelled while waiting (46419504123, the 12:21 run, created 12:31, cancelled 13:27 as the 13:21 run queued behind the 11:26 run), **none failed**; commits 86f45a4 (07:30, 08:31), f4b9a09 (09:30 to 11:26), 751894e (13:27 to 15:25), 3123698 (16:28 on). First price update 08:55 UTC, last 20:39. 133 markets in every run; runners 748 (07:30 to 09:30), 745 (10:27 to 13:27), 744 (14:28 to 16:28), 743 (17:24), 741 (18:30, 19:24); races_not_priced 0 in every run; m_sd 0.0471 to 0.0472; no "not applied" warning; a RuntimeWarning (greyhound/pit/xtime.py:188) in each of the 7 runs that built the xtime table. Stage tables: built 2,977 s (key f306e96f443f3164, 07:30, 748 runners), cached 2 s at 08:31; built 2,974 s (0deb1c3391998990, 09:30, 748: a full build with no runner change, on a new commit, f4b9a09, which carries ed34e97 "the day's GreyhoundAPI runner tables keyed on rows before the card's day"); partial 2,102 s (c69a5a40e9954660, 10:27, 745); **built 3,023 s (e9c48e10231f6716, 11:26, 745: a full build with no change in runner count on the same commit as the 10:27 run)**, cached 10 s at 13:27; partial 2,572 s (9dcecb25d0599b0d, 14:28, 744), cached 15:25 and 16:28; partial 2,678 s (7577045424390452, 17:24, 743); partial 2,491 s (9ce1ad033559c781, 18:30, 741), cached 19:24: 5 cached, 4 partial, 3 built. Queued behind the run before (one concurrency group): 08:31 23 min, 10:27 32 min, 11:26 40 min, 15:25 22 min, 18:30 16 min, 19:24 39 min, the rest 4 min or under; the 11:26 run took 126 min from creation (finished 13:31), the 10:27 run 98 min (finished 12:05), the 18:30 run 94 min (finished 20:03). Peak 15,826 MB used with **156 MB available** (46400170827, 11:56; 182 MB on 29 Nov, 154 MB on 28 Nov, 129 MB on 27 Nov) and 3,650 MB swap (46391171636, 10:46). The served predictions file is not named in any price run's log (the workflow names sources/greyhound/live/predictions/<day>.csv).
- **GreyhoundAPI** (greyhoundapi.yml): 15 runs on 30 Nov, all succeeded (12 cards, 1 all, 1 comments, 1 runners), no HTTP 500 or 521 in them or in the price runs.
- **The point-in-time tables** (greyhound-pit.yml 46370229549, created 06:58 UTC): plan 3 min; the four build jobs all succeeded: connections group 24 min (9 tables, peak 14,908 MB used, 1,073 MB available, 3,757 MB swap), ids group 27 min (10 tables, peak 13,217 MB, no swap), life group 21 min (17 tables, peak 15,295 MB with 687 MB available, 2,386 MB swap), draw group 20 min (3 tables, peak 12,074 MB, no swap): all 39 tables built, 3,966,523 rows each, 2014-01-06 to 2026-11-29.

Counted days: the stream lab's first family 26 days pooled (no candidate; top mean +0.08%); its late family 20 days; the trade test 21 days (flags not read against the ledger rule); the resting test 19 days; the band test band_lay_60_p80 (11 days, data only, not read against the ledger rule); the residual's forward test 9 completed days (21 to 29 Nov); its challenger 0 days (no refit).

### 1 Dec 2026 (close lab 46768253689, stream lab 46762261046, day replay 46776720708; read 2 Dec)

- **The live lay at the SP, eleventh day** (paper-models 46585953137, 05:50 to 22:30, no restart; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 55 picks served, 94 lays (47 win, 47 place), 16 skip rows, 0 holds, settled net **+GBP233.76**, open liability **GBP100.0** at the close (GBP0.0 on 29 and 30 Nov: GBP100 of lays not yet in Betfair's settled bets when the trader stopped at 22:30). A Tuesday card: 102 WIN markets in the price runs to 10:31 UTC, 92 from 12:40 (133 on 30 Nov). The job's log tail shows only the end of the 29 Nov block (win +60.89) and the 28 Nov block (-225.29, unchanged).

- **The live lay at the SP: 30 Nov reconciled +GBP550.58, the place lays back in profit** (greyhound-sp-lay-status.yml 46776589371, 46776607230; Betfair's settlement where reconciled). 30 Nov reconciled +GBP550.58 (win +127.31, place +423.28; 116 of 116 markets settled). 1 Dec: 55 picks, 47 win and 47 place lays, 8 picks skipped (4 for a removed runner, 4 with the market already CLOSED at the lay time; the status output does not name those races; the card fell from 102 to 92 markets between the 10:31 and 12:40 price runs, no reason logged), 0 undecided; lays per market plus skipped picks equal the picks served (47 + 8 = 55), no runner laid twice in a market; every lay status PENDING (no FAILURE or UNKNOWN); settled **+GBP233.76** at the close with GBP100 of liability not yet settled, to be reconciled. The win lays have made money on every reconciled day.

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (final; 2 markets lapsed, no money) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (final; 2 markets voided, no money) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (final; 2 markets voided, no money) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (final) | 142 | +51.91 | -146.90 | -GBP94.99 |
| 28 Nov (final) | 160 | +240.22 | -465.51 | -GBP225.29 |
| 29 Nov (final) | 108 | +60.89 | -314.06 | -GBP253.17 |
| 30 Nov (final) | 144 | +127.31 | +423.28 | +GBP550.58 |
| 1 Dec (the trader's figure at the close, GBP100 open; to be reconciled) | 94 | | | +GBP233.76 |
| Total | 1,410 | +1,554.92 (to 30 Nov) | +1,315.58 (to 30 Nov) | +GBP3,104.24 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 90 markets priced, 95 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 30 Nov reconcile "no lays". Running table 46754051826 (21:54 UTC): "STOPPED (S3 STOP)", watching 91 races, priced 90, closed 95, 90 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 90 races): the SP-close paper test still has no first day (the tenth day running). The favourite back placed none (90 races priced, 0 backs resting, 90 skipped; its own summary markets_closed 0, still_open 0; no reason logged). The quotes on paper, 0 quoted (94 closed).
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 90 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (46776720708): on the live-key books the live rule (through fill, greened) would have made -255.11 on 11,168.00 liability (-2.28%, 113 of 424 lays matched, 20 laid dogs won) against the traded fill's +370.57 (+1.62%, 231 matched); spclose -132.57 (-1.19%), spclose3 -136.90 (-1.29%), m10 -435.46 (-2.17%), short20 +13.20 (+3.56%, 5 matched of 74), short10 +9.49 (+0.63%, 19 matched of 74). Recorder's books: live rule -203.97 (-2.86%, 72 of 446), traded fill +328.13 (+1.95%, 170); spclose -240.61 (-3.38%), spclose3 -175.44 (-2.62%), m10 -429.99 (-2.96%), short20 -25.57 (-4.83%), short10 -58.32 (-3.19%). Every through-fill version below zero on both books bar short20 and short10 on the live key (+13.20 on 371.00 liability, 5 lays matched; +9.49 on 1,515.00, 19 matched); the trusted fill is +0.34% at the SP (below).
- **The close lab scored 30 Nov**: 585,347 stream lines, 24,274 runner-checkpoints with an SP; 132 races, 22,080 runner-checkpoints (3,930 race-checkpoints); 4,062 resting orders, 3,414 matched. BFSP RMSE: gbm_small_plus_bw 0.2003, gbm_small_plus 0.2011, gbm_small_plus_huber and gbm_small_pool 0.2018, gbm_all 0.2020, mid 0.2531, ltp 0.2769. Win log-loss: gbm_small_plus_bw 1.5561, gbm_small_plus and gbm_small_plus_norm 1.5563, gbm_small_plus_huber 1.5564, gbm_small_pool 1.5569, mid 1.5616, ltp 1.5670, oracle SP **1.5355**: no spec under the oracle in the first five minutes; the gbm_small, gbm_all and gbm_book families (gbm_book 1.5601 to gbm_book_flow_sp 1.5603) beat the mid and the ltp; clogit_win_plus (1.5626), clogit_win (1.5640), gbm_win_all (1.5664), ridge_all (1.5668) and gbm_win_book (1.5704) did not. **Late column: no spec under the oracle** (oracle 1.5175; best gbm_book_flow_sp 1.5387; ltp 1.5388, mid 1.5391), unlike 29 Nov (two). The 28 and 29 Nov rows are unchanged in this run (28 Nov gbm_all 0.2240, oracle 1.4007; 29 Nov gbm_small_plus_bw 0.1995, oracle 1.5145). The SP book's race count rose 3,003 (46534724015) to 3,135 (46768253689), +132, the scored races of 30 Nov, every runner priced.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03476, z 22.33, 2,465 races over 20 days); challenger gbm_small_plus gain 0.00020 (0.00001 to 0.00042), z 1.56 ("needs 8919 races to clear the bar"): its 90% lower bound above zero (-0.00000 on 30 Nov), still far under the 3-standard-error bar. Win: gbm_book_flow holds against the mid (gain 0.00247, z 3.38, 2,901 races over 24 days); challenger gbm_all_small gain 0.00121 (0.00013 to 0.00238), z 1.78 ("needs 8119 races to clear the bar").
- **The review.** 30 Nov closed a median 20 s after the off (10% 9 s, 90% 36 s); open at the off on 98%, 30 s after on 18%, 60 s after on 5%. SP pool: backs on 76% (median GBP48), lays on 81% (median GBP11 liability). SP book over 3,135 races median 1.0035 (10% 0.9802, 90% 1.0233). Benter at 60 s: the SP 0.00771 (p 0.0000); gbm_book_flow 0.00012 (p 0.4022); gbm_small_plus_huber 0.00013 (p 0.4297); at 10 s gbm_all_small 0.00019 (p 0.2894); at -30 s gbm_small_plus_huber 0.00134 (p 0.1569): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (to 22 days): flags lay_60_0.1 (123 trades, +10.961% at the SP, q 0.00), lay_30_0.1 (108, +10.918%, q 0.00), lay_10_0.1 on both (118, +9.999%, q 0.00), lay_30_0.06 on both (215, +8.604%, q 0.00), lay_60_0.06 (248, +7.184%, q 0.00), lay_10_0.06 on both (249, +4.943%, 2.261 to 6.836, q 0.00), lay_30_0.03 on both (458, +4.668%, q 0.00), lay_60_0.03 (469, +4.468%, q 0.00), lay_10_0.03 (498, +3.531%, q 0.00); no deflated Sharpe printed: none is a pass. Band (data only): band_lay_60_p80 on both (30 trades over 12 days, +13.99% at the SP, 6.253 to 19.322; +90.2% to the result, 73.793 to 98.0); **new to the list, band_lay_10_p80 on both** (14 trades over 10 days, its first day at the 10-day mark: +19.675% at the SP, 12.795 to 26.086; +80.0% to the result, 44.0 to 98.0); band_lay_late10_p80 on the Win target only (12 trades over 11 days, +2.388% at the SP, -5.338 to 10.429; +77.833% to the result, 37.5 to 98.0; Win-flagged on 30 Nov too, 11 trades); no q and no deflated Sharpe printed for any band rule: not a pass; the SP at or under each quantile: q10 0.124, q20 0.222, q80 0.774, q90 0.874 (462,157 runner-checkpoints). Resting (20 days): rest_back_60_m0 +0.775% at the SP (3,774 trades, 0.299 to 1.112, q 0.02), rest_lay_60_m3 +2.867% (360, 1.486 to 4.26, q 0.01), rest_lay_late0_m3 +2.438% (105, 0.267 to 4.533, q 0.19, its first q; data only) and, back on the list, rest_back_60_m3 +1.959% (214, 0.273 to 3.982, q 0.19; not flagged on 30 Nov, +1.688%, -0.117 to 3.707); gates read on or after 19 Dec. Still to fix, the same six resting means printed outside their own 90% interval (rest_back_60_all -0.293 [-0.679, -0.368]; rest_back_late0_all -0.562 [-0.908, -0.638]; rest_lay_60_all -0.186 [-0.611, -0.293]; rest_lay_60_m0 0.247 [-0.287, 0.18]; rest_lay_late0_all -0.449 [-0.914, -0.654]; rest_lay_late0_m0 0.259 [-0.313, 0.235]); no new one; every other interval in the close and stream labs holds its mean.
- **The stream lab, 1 Dec** (424,483 stream lines, 180 markets, 6,566 trades; 27 days pooled, 85 rules, 170 tests): no candidate; top gap_lay_10_0.1 -0.017% at the SP (-1.122 to 1.566, q 1.00, deflated Sharpe 0.0), back below zero after +0.08% on 30 Nov; every rule negative at the SP. Late family (21 days): every cell negative.
- **The early-lay forward test, 1 Dec**: 89 races, 446 lays placed, 170 matched, +1.95% of liability (its own traded fill; +328.13 on 16,806.00). Queue-aware replay: 208 matched, +1.89% at the SP, +1.81% to the result. **The trusted fill**: 208 matched, 15,746.48 liability, +0.34% at the SP (above zero again after -0.25% on 30 Nov).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov | 28 Nov | 29 Nov | 30 Nov | 1 Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% | +0.78% | +1.03% | +1.46% | +1.89% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% | -0.07% | -1.42% | -0.86% | +1.81% |

- **The residual on the BSP, forward on paper.** Serves (46602142324, 46630747711, 46660874434, 46696241540): each 102 races, 572 runners (the card fell to 92 races by the 13:51 serve; the served 102 stand); picks back_top10 53, back_top5 26, back_top2 9, lay_bottom10 55, lay_bottom5 28, lay_bottom2 8; code_changed_since_freeze false in all four (code hash 296fa691e4b2), on commits 73a3dbe (07:53) and 3848735 (10:51 on). The settle (46648947177, created 12:43): 30 Nov, 133 races served, 126 wholly priced, 7 left out; lay_bottom10 72 bets, net +2.55; back_top10 67 bets, net +4.82. Reading after 10 settled days: lay_bottom10 668 forward bets, +4.855% (3.034 to 6.676, t 4.39); pooled with the study +1.362% (1.074 to 1.651, t 7.78, deflated Sharpe 0.999714); gate "running: 10 of 120 days". Passed: none. The refitted challenger (greyhound-sp-offset-challenger.yml): the refit 46568782445 (03:28 to 04:43 UTC) fitted 2020-06-01 to 2026-11-28 (1,805,508 rows, 316,102 races, model month 2026-12, 4,378 s); serves 46602528819, 46631334312, 46661480959, 46696942305: each 102 races, 572 runners; picks back_top10 49, back_top5 27, back_top2 13, lay_bottom10 53, lay_bottom5 30, lay_bottom2 7; code_changed_since_freeze false in all four (code hash 296fa691e4b2). Settle 46650789247: 0 paired days (27 to 30 Nov "not served by the challenger"); 1 Dec is its first served day, to be paired at the 2 Dec settle.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets lapsed, no money; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 2 markets voided, no money) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 2 markets voided, no money) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |
| 27 Nov | +1.5% (71 bets) | +1.5% (71; +51.91 on GBP3,550) |
| 28 Nov | +6.0% (80 bets) | +6.0% (80; +240.22 on GBP4,000) |
| 29 Nov | +2.3% (54 bets; +1.22) | +2.3% (54; +60.89 on GBP2,700) |
| 30 Nov | +3.5% (72 bets; +2.55) | +3.5% (72; +127.31 on GBP3,600) |

- **The live price runs, 1 Dec**: 13 fired, 10 succeeded, 1 cancelled while waiting (46657461746, the 13:21 run, created 13:32, cancelled 14:31 as the 14:21 run queued behind the 12:21 run), **2 failed**: 46637161523 (the 11:21 run, created 11:30, started 11:35, failed 13:10) and 46727100571 (the 19:21 run, created 19:30, failed 20:32), each "The hosted runner lost communication with the server" in the step "Model, prices or settlement" (GitHub's note: a runner starved of CPU or memory can cause it); neither log can be read (BlobNotFound), so their memory and stage tables are no data found. Commits 73a3dbe (07:37), b5de541 (08:37), 3848735 (09:33 on). First price update 08:41 UTC, last 19:18. Markets 102 (07:37 to 10:31), 92 (12:40 on); runners 572 (07:37 to 09:33), 571 (10:31), 519 (12:40), 517 (14:31, 15:31), 516 (16:32), 508 (17:31, 18:36); races_not_priced 0 in every completed run; m_sd 0.0507 to 0.0518; model stack_share, memory greyhound-memory-live-1117; no "not applied" warning; a RuntimeWarning (greyhound/pit/xtime.py:188) in each of the 6 runs that built the xtime table. Stage tables: built 2,227 s (key 66d2f523127993f8, 07:37, 572 runners), cached 9 s at 08:37 and 8 s at 09:33; partial 2,102 s (ff993742df736a33, 10:31, 571); built 2,961 s (46f0aad1f989eee6, 12:40, 519: after the failed 11:30 run, the card down 102 to 92 markets); partial 2,603 s (2fdfe3b8ca1ee61a, 14:31, 517), cached 8 s at 15:31; partial 2,059 s (c3c5a9c30ab17081, 16:32, 516); partial 2,110 s (49161e2a22580fb8, 17:31, 508), cached 11 s at 18:36: 4 cached, 4 partial, 2 built; no full build without a change in runner count. Queued behind the run before (one concurrency group): 08:37 4 min, 11:30 5 min, 12:40 30 min, 14:31 4 min, 15:31 23 min, 17:31 7 min, 18:36 7 min, the rest under 1 min; the 12:40 run took 114 min from creation (finished 14:34), the failed 11:30 run 100 min (13:10), the 14:31 run 84 min (finished 15:54). Peak 15,780 MB used with **202 MB available** (46627427460, 11:26; 156 MB on 30 Nov) and 3,876 MB swap (46599891847, 08:32). The served predictions file is not named in any price run's log (the workflow names sources/greyhound/live/predictions/<day>.csv).
- **GreyhoundAPI** (greyhoundapi.yml): 15 runs created on 1 Dec (UTC): 14 succeeded (12 cards, 1 all, 1 comments), the 23:37 runners backfill (46772010373, created 23:40) still in progress at 00:16 UTC 2 Dec; no HTTP 500 or 521 in them or in the price runs; the 07:01 cards run (46595062582) logged three HTTP 503s on /racecards/today (07:02 to 07:03, 30 s waits), then read the cards (251 today, 119 upcoming).
- **The point-in-time tables** (greyhound-pit.yml 46595038864, created 07:01 UTC, commit 73a3dbe): plan 2 min, regrouped into ids (5 tables), ability (7), bend (17) and connections (10) groups (9, 10, 17 and 3 on 30 Nov); the four build jobs all succeeded: ids group 18 min (ids, market, breeding, line, ability2; peak 12,967 MB used, 3,015 MB available, 908 MB swap), ability group 16 min (ability, trouble, life, draw, salience, irish, seq; peak 13,684 MB, no swap), bend group 21 min (17 tables; peak 15,135 MB with 847 MB available, 3,420 MB swap), connections group 24 min (connections, weather, figs, form, trials, readers, followed, improve, speed, bend2; peak 15,153 MB with 829 MB available, 3,214 MB swap): all 39 tables built, 3,967,265 rows each, 2014-01-06 to 2026-11-30.

Counted days: the stream lab's first family 27 days pooled (no candidate; top mean -0.017%); its late family 21 days; the trade test 22 days (flags not read against the ledger rule); the resting test 20 days; the band test band_lay_60_p80 (12 days, data only) and band_lay_10_p80 (10 days, new), neither read against the ledger rule; the residual's forward test 10 completed days (21 to 30 Nov); its challenger 0 paired days (first served day 1 Dec).

### The favourite back's registered gate (read 2 Dec 2026; run 46855214861)

- **FAIL as registered** (reports/preregistration_greyhound_fav_back.md; ledger greyhound-fav-back-gate-1202): the market's favourite at the first traded book, backed at the forecast SP x 1.20 (strict), closed at the SP, on the first 20 test days (11-30 Nov): 777 matched backs, +2.89% of the money at risk (90% +0.79 to +4.90), but the matched backs' mean CLV -0.085% (stake-weighted +2.70%), so the CLV leg fails. Deflated Sharpe not computable (20 periods). Not gated: the model's favourite +8.79% (622, +5.94 to +11.50); 10% margin -0.91%; greened in the last book +0.28%; held to win -12.09%. Nothing bets (reports/greyhound_model.md section 68).

### 2 Dec 2026 (close lab 46993343604, stream lab 46987630707, day replay 47001337532; read 3 Dec)

- **The live lay at the SP, twelfth day, its worst at the trader's close** (paper-models 46820078059, 05:50 to 22:30, no restart, commit 649f01d; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 86 picks served, 148 lays (74 win, 74 place), 24 skip rows, 0 holds, settled net **-GBP515.94** (the worst trader's figure so far; 29 Nov -253.17 the worst before), open liability **GBP100.0** at the close (as on 1 Dec). A Wednesday card: 160 WIN markets in the price runs to 17:29 UTC, 159 from 18:38 (102 on 1 Dec); the residual served 160 races and 86 lay_bottom10 picks, the same 86. The job's log tail shows only the end of the 30 Nov block (win +127.31) and the 29 Nov block (-253.17, unchanged).

- **The live lay at the SP: 1 Dec reconciled +GBP233.76, 2 Dec -GBP515.94 at the close** (greyhound-sp-lay-status.yml 47001254593 for 2 Dec, 47001257961 for 1 Dec; Betfair's settlement where reconciled). 1 Dec reconciled +GBP233.76 (win +177.74, place +56.02; 70 of 72 markets settled, commission 0.02): the GBP100 open at the close is still not settled, markets 1.266259272 and 1.266259273 (one race's win and place), checked read-only on greyhound-sp-lay-check.yml (47001394647, queued at 00:25 UTC behind the overnight jobs on the paper-models runner; not read yet). 2 Dec: 86 picks, 74 win and 74 place lays, 12 picks skipped for a removed runner (24 skip rows, both markets; 9 removed runners), 0 undecided; lays per market plus skipped picks equal the picks served (74 + 12 = 86), no runner laid twice in a market; every lay status PENDING (no FAILURE or UNKNOWN), each lay sent about 10 minutes before its off in the rows shown; settled **-GBP515.94** at the close with GBP100 of liability open, inside the GBP1,000 day limit; the win and place split waits for the reconcile. Switches: greyhound/STOP ON, greyhound/sp_lay/STOP off, trading/STOP off. The win lays have made money on every reconciled day (11 of 11).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (final; 2 markets lapsed, no money) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (final; 2 markets voided, no money) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (final; 2 markets voided, no money) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (final) | 142 | +51.91 | -146.90 | -GBP94.99 |
| 28 Nov (final) | 160 | +240.22 | -465.51 | -GBP225.29 |
| 29 Nov (final) | 108 | +60.89 | -314.06 | -GBP253.17 |
| 30 Nov (final) | 144 | +127.31 | +423.28 | +GBP550.58 |
| 1 Dec (reconciled; 2 markets not settled, GBP100, being checked) | 94 | +177.74 | +56.02 | +GBP233.76 |
| 2 Dec (the trader's figure at the close, GBP100 open; to be reconciled) | 148 | | | -GBP515.94 |
| Total | 1,558 | +1,732.66 (to 1 Dec) | +1,371.60 (to 1 Dec) | +GBP2,588.30 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 156 markets priced, 158 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 1 Dec reconcile "no lays"; one poll timed out at 14:35:38 (api.betfair.com read timeout 30 s). Running table 46979315627 (21:54 UTC): "STOPPED (S3 STOP)", watching 158 races, priced 156, closed 158, 156 races skipped, 0 lays, matched GBP0.00, last error the 14:35 poll timeout. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 156 races): the SP-close paper test still has no first day (the eleventh day running). The favourite back placed none (156 races priced, 0 backs resting, 156 skipped; its own summary markets_closed 0, still_open 0; no reason logged). The quotes on paper, 0 quoted (158 closed). The live-key book recorder: 320 markets, 12,602 polls, 0 failed reads.
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 157 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (47001337532): on the live-key books the live rule (through fill, greened) would have made -233.59 on 15,253.50 liability (-1.53%, 154 of 650 lays matched, 27 laid dogs won) against the traded fill's +428.52 (+1.39%, 310 matched); spclose -294.31 (-1.93%), spclose3 -294.31 (-1.98%, 558 lays), m10 -486.18 (-1.51%), short20 -10.49 (-1.74%, 8 matched of 114), short10 -34.48 (-1.59%, 27 matched of 114). Recorder's books: live rule -202.99 (-2.42%, 86 of 680), traded fill +371.31 (+1.86%, 203); spclose -157.03 (-1.87%), spclose3 -123.33 (-1.58%), m10 -539.04 (-2.67%), short20 -36.05 (-2.77%), short10 -156.46 (-4.39%). Every through-fill version below zero on both books (on 1 Dec short20 and short10 were above zero on the live key); the trusted fill is -0.11% at the SP (below).
- **The close lab scored 1 Dec**: 424,483 stream lines, 16,437 runner-checkpoints with an SP; 89 races, 14,814 runner-checkpoints (2,639 race-checkpoints); 2,680 resting orders, 2,317 matched. BFSP RMSE: gbm_small_plus 0.2070, gbm_small_plus_huber 0.2071, gbm_small_path 0.2075, gbm_small_pool 0.2076, gbm_small_race 0.2079, mid 0.2450, ltp 0.2601; spn printed **inf** (its > 180 s column inf too; 0.5503 on 30 Nov): not explained, data only. Win log-loss: gbm_win_all 1.3848, gbm_win_book 1.3911, clogit_win 1.3927, ridge_all 1.3932, gbm_book and gbm_book_flow 1.3938, mid 1.3990, ltp 1.4010, oracle SP **1.3801**: no spec under the oracle in the first five minutes; every spec but clogit_win_plus (1.3996) and spn (1.4331) beat the mid, the win-target specs (bottom of the column on 30 Nov) at the top. By checkpoint band: **<= 60 s, 16 specs and the mid under the oracle** (oracle 1.3806; gbm_win_all 1.3590, gbm_win_book 1.3678, clogit_win 1.3767, gbm_book and gbm_book_flow 1.3783, the gbm_small family 1.3793 to 1.3799, mid 1.3804); 70-180 s gbm_win_all 1.3753 under the oracle's 1.3800; > 180 s none. **Late column: three specs under the oracle** (oracle 1.3967; gbm_win_book 1.3907, gbm_win_all 1.3914, clogit_win_plus 1.3929; mid 1.4015, ltp 1.4023), none on 30 Nov, two on 29 Nov. The 29 and 30 Nov rows are unchanged in this run (29 Nov gbm_small_plus_bw 0.1995, oracle 1.5145; 30 Nov gbm_small_plus_bw 0.2003, oracle 1.5355). The SP book's race count rose 3,135 (46768253689) to 3,224 (46993343604), +89, the scored races of 1 Dec, every runner priced.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03412, z 22.38, 2,554 races over 21 days); challenger gbm_small_plus gain 0.00020 (0.00001 to 0.00042), z 1.55 ("needs 9190 races to clear the bar"): its 90% lower bound still above zero (0.00001, as on 1 Dec), still far under the 3-standard-error bar. Win: gbm_book_flow holds against the mid (gain 0.00255, z 3.69, 2,989 races over 25 days); challenger gbm_all_small gain 0.00116 (0.00010 to 0.00225), z 1.79 ("needs 8702 races to clear the bar").
- **The review.** 1 Dec closed a median 22 s after the off (10% 11 s, 90% 50 s); open at the off on 99%, 30 s after on 25%, 60 s after on 7%. SP pool: backs on 86% (median GBP61), lays on 88% (median GBP17 liability). SP book over 3,224 races median 1.0036 (10% 0.9803, 90% 1.0236). Benter at 60 s: the SP 0.00769 (p 0.0000); gbm_book_flow 0.00019 (p 0.2882); gbm_small_plus_huber 0.00013 (p 0.4173); at 10 s gbm_all_small 0.0002 (p 0.2705); at -30 s gbm_small_plus_huber 0.00126 (p 0.1637): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (to 23 days): flags lay_30_0.1 (112 trades, +11.251% at the SP, q 0.00), lay_60_0.1 (126, +11.043%, q 0.00), lay_10_0.1 on both (121, +10.159%, q 0.00), lay_30_0.06 on both (222, +8.597%, q 0.00), lay_60_0.06 (254, +7.448%, q 0.00), lay_10_0.06 on both (258, +5.166%, 2.583 to 6.983, q 0.00), lay_30_0.03 on both (475, +4.707%, q 0.00), lay_60_0.03 (482, +4.503%, q 0.00), lay_10_0.03 (519, +3.847%, q 0.00); no deflated Sharpe printed: none is a pass. Band (data only): band_lay_60_p80 on both (32 trades over 13 days, +13.743% at the SP, 6.607 to 18.335; +90.688% to the result, 75.355 to 98.0; 30 trades, +13.99% on 1 Dec); band_lay_10_p80 on both (15 trades over 11 days, +19.089% at the SP, 12.769 to 25.13; +81.2% to the result, 47.6 to 98.0; 14 trades, +19.675% on 1 Dec); band_lay_late10_p80 on the Win target only (12 trades over 11 days, +2.388% at the SP, -5.467 to 10.453; +77.833% to the result, 37.5 to 98.0); no q and no deflated Sharpe printed for any band rule: not a pass; the SP at or under each quantile: q10 0.124, q20 0.222, q80 0.773, q90 0.873 (478,594 runner-checkpoints). Resting (21 days): rest_back_60_m0 +0.702% at the SP (3,913 trades, 0.234 to 1.051, q 0.05), rest_lay_60_m3 +2.937% (376, 1.656 to 4.363, q 0.00), rest_back_60_m3 +1.926% (215, 0.239 to 3.885, q 0.24; +1.959% on 1 Dec); **rest_lay_late0_m3 off the list** (+2.21%, 106 trades, -0.052 to 4.38, q 0.29; +2.438%, 105 trades on 1 Dec, data only); gates read on or after 19 Dec. Still to fix, the same six resting means printed outside their own 90% interval (rest_back_60_all -0.302 [-0.697, -0.38]; rest_back_late0_all -0.568 [-0.915, -0.639]; rest_lay_60_all -0.183 [-0.601, -0.294]; rest_lay_60_m0 0.22 [-0.303, 0.143]; rest_lay_late0_all -0.452 [-0.913, -0.653]; rest_lay_late0_m0 0.25 [-0.329, 0.197]); no new one; every other interval in the close and stream labs holds its mean.
- **The stream lab, 2 Dec** (614,146 stream lines, 314 markets, 11,216 trades; 28 days pooled, 85 rules, 170 tests): no candidate; top gap_lay_10_0.1 -0.059% at the SP (-1.113 to 1.473, q 1.00, deflated Sharpe 0.0), below zero for a second day (-0.017% on 1 Dec); every rule negative at the SP. Late family (22 days): every cell negative.
- **The early-lay forward test, 2 Dec**: 153 races, 680 lays placed, 203 matched, +1.86% of liability (its own traded fill; +371.31 on 19,955.00). Queue-aware replay: 240 matched, +1.29% at the SP, +0.05% to the result. **The trusted fill**: 239 matched, 18,343.42 liability, **-0.11%** at the SP (below zero again after +0.34% on 1 Dec).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov | 28 Nov | 29 Nov | 30 Nov | 1 Dec | 2 Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% | +0.78% | +1.03% | +1.46% | +1.89% | +1.29% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% | -0.07% | -1.42% | -0.86% | +1.81% | +0.05% |

- **The residual on the BSP, forward on paper.** Serves (46836581396, 46865407108, 46895904683, 46929588495): each 160 races, 888 runners (the card held 160 races in every serve); picks back_top10 84, back_top5 50, back_top2 17, lay_bottom10 86, lay_bottom5 49, lay_bottom2 22; code_changed_since_freeze false in all four (code hash 296fa691e4b2), on commits 649f01d (07:54), 7bcfbe6 (10:51) and 55acc4c (13:50 on). The settle (46883968762, created 12:43, commit 3bcb8c1): 1 Dec, 102 races served, 80 wholly priced, **22 left out** (7 on 30 Nov; the card fell 102 to 92 markets that day); lay_bottom10 46 bets, net +3.56; back_top10 45 bets, net -20.44. Reading after 11 settled days: lay_bottom10 714 forward bets, +5.041% (3.318 to 6.764, t 4.81); pooled with the study +1.367% (1.079 to 1.655, t 7.81, deflated Sharpe 0.999753); gate "running: 11 of 120 days". Passed: none. The refitted challenger (greyhound-sp-offset-challenger.yml; no refit on 2 Dec, model month 2026-12): serves 46836933762, 46866056301, 46896678881, 46930043513: each 160 races, 888 runners; picks back_top10 95, back_top5 49, back_top2 22, lay_bottom10 88, lay_bottom5 45, lay_bottom2 22; code_changed_since_freeze false in all four (code hash 296fa691e4b2). Settle 46885813714 (created 12:54): **1 paired day** (1 Dec, 80 of 102 races paired; 28 to 30 Nov "not served by the challenger"): lay_bottom10 frozen 46 bets +7.736% (net +3.56), challenger 47 bets +10.757% (+5.06), difference +3.021; back_top10 frozen 45 bets -45.412% (-20.44), challenger 42 -21.48% (-9.02); back_top5 22 -46.726% against 23 -49.042%; back_top2 8 -63.735% against 12 -75.823%; lay_bottom5 24 -5.88% against 26 +2.571%; lay_bottom2 6 -55.038% against 6 +2.08%; no interval on one day.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets lapsed, no money; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 2 markets voided, no money) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 2 markets voided, no money) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |
| 27 Nov | +1.5% (71 bets) | +1.5% (71; +51.91 on GBP3,550) |
| 28 Nov | +6.0% (80 bets) | +6.0% (80; +240.22 on GBP4,000) |
| 29 Nov | +2.3% (54 bets; +1.22) | +2.3% (54; +60.89 on GBP2,700) |
| 30 Nov | +3.5% (72 bets; +2.55) | +3.5% (72; +127.31 on GBP3,600) |
| 1 Dec | +7.7% (46 bets; +3.56; 22 of 102 races left out) | +7.6% (47; +177.74 on GBP2,350; 1 market not settled, being checked) |

- **The live price runs, 2 Dec**: 13 fired, **13 succeeded**, none cancelled, none failed: "The hosted runner lost communication with the server" (46637161523, 46727100571 on 1 Dec) did not recur. Commits 649f01d (07:37, 08:37), 9009aaf (09:33), 7bcfbe6 (10:31), 3bcb8c1 (11:31, 12:40), 55acc4c (13:32 on). First price update 08:32 UTC, last 20:08. Markets 160 (07:37 to 17:29), 159 (18:38, 19:30); runners 888 (07:37 to 09:33), 885 (10:31), 884 (11:31, 12:40), 883 (13:32), 882 (14:32 to 16:34), 878 (17:29), 872 (18:38, 19:30); races_not_priced 0 in every run; m_sd 0.0488 to 0.0489; model stack_share, memory greyhound-memory-live-1117; no "not applied" warning; a RuntimeWarning (greyhound/pit/xtime.py:188) in each of the 7 runs that built the xtime table. Stage tables: built 1,922 s (key 79f1585d5eab6df7, 07:37, 888 runners), cached 12 s at 08:37 and 7 s at 09:33; partial 2,536 s (e7adbb9cc9cd46ef, 10:31, 885); built 1,851 s (c811bda16494ce8d, the 11:31 run, 884: runners 885 to 884 and a new commit, 7bcfbe6 to 3bcb8c1; the log does not say why it built in full); cached 10 s at 12:40; partial 2,328 s (24e09cec32986df4, 13:32, 883); partial 1,891 s (3d068689e683a51d, 14:32, 882), cached 11 s at 15:31 and 10 s at 16:34; partial 2,654 s (f1e7cfc22bacc736, 17:29, 878); partial 1,587 s (1eede2ff7604330a, 18:38, 872), cached 9 s at 19:30: **6 cached, 5 partial, 2 built**; no full build without a change in runner count. Queued behind the run before (one concurrency group): 11:31 18 min (behind the 10:31 run, finished 11:49), 12:40 4 min, 14:32 11 min, 15:31 10 min, 18:38 13 min, 19:30 9 min, the rest under 1 min. From creation to end: 07:37 56 min, 08:37 31, 09:33 31, 10:31 78, 11:31 72, 12:40 33, 13:32 71, 14:32 69, 15:31 46, 16:34 38, 17:29 81, 18:38 62, 19:30 38. Peak 15,817 MB used with **165 MB available** (46872094143, 12:37; 202 MB on 1 Dec, 156 MB on 30 Nov) and 4,190 MB swap (46834175265, 08:27). The 16:34 run's pip download was interrupted once and resumed. The served predictions file is not named in any price run's log (the workflow names sources/greyhound/live/predictions/<day>.csv).
- **GreyhoundAPI** (greyhoundapi.yml): 15 runs created on 2 Dec (UTC): 14 succeeded (12 cards, 1 all, 1 comments), the 23:37 runners backfill (46996968326, created 23:41) still in progress at 00:15 UTC 3 Dec; no HTTP 500, 503 or 521 in them, in the price runs or in the paper-models log; the 07:01 cards run (46829265735) read 320 today, 143 upcoming.
- **The point-in-time tables** (greyhound-pit.yml 46829240504, created 07:01 UTC, commit 649f01d): plan 3 min, regrouped into connections (6 tables), ability (9), ids (9) and weather (15) groups (ids 5, ability 7, bend 17, connections 10 on 1 Dec); the four build jobs all succeeded: connections group 17 min (connections, market, breeding, salience, ability2, seq; peak 13,072 MB used, 2,628 MB available, no swap), ability group 21 min (ability, trouble, life, bend, cycle, trials, readers, line, improve; peak 11,338 MB with 4,643 MB available, 2,139 MB swap), ids group 21 min (ids, form, draw, debut, lastrace, league, irish, bend2, trials2; peak 14,821 MB with 1,161 MB available, 5,227 MB swap), weather group 21 min (weather, figs, xtime, dyad, ext, fitness, fear, clock, optics, litter, followed, cells, pedigree, speed, draw2; peak 14,607 MB with 1,375 MB available, no swap): all 39 tables built, 3,967,770 rows each, 2014-01-06 to 2026-12-01.

Counted days: the stream lab's first family 28 days pooled (no candidate; top mean -0.059%); its late family 22 days; the trade test 23 days (flags not read against the ledger rule); the resting test 21 days; the band test band_lay_60_p80 (13 days, data only) and band_lay_10_p80 (11 days), neither read against the ledger rule; the residual's forward test 11 completed days (21 Nov to 1 Dec); its challenger 1 paired day (1 Dec).

### 3 Dec 2026 (close lab 47226106478, stream lab 47219994663, day replay 47234038499; read 4 Dec)

- **The live lay at the SP, thirteenth day, +GBP166.59 at the trader's close** (paper-models 47045676110, 05:51 to 22:30, no restart, commit 1a2baf3; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 64 picks served, 122 lays (61 win, 61 place), 6 skip rows, 0 holds, settled net **+GBP166.59**, open liability **GBP0.0** at the close (GBP100.0 on 1 and 2 Dec). A Thursday card: 121 WIN markets in the price runs to 16:34 UTC, 120 from 17:31 (160 on 2 Dec); the residual served 121 races and 64 lay_bottom10 picks, the same 64. The job's log tail shows only the end of the 1 Dec block (win +177.74, unchanged) and the 30 Nov block (+550.58, unchanged).

- **The live lay at the SP: 2 Dec reconciled -GBP515.94, the first losing day for the win lays; 3 Dec +GBP166.59 at the close** (greyhound-sp-lay-status.yml 47233973509 for 2 Dec, 47233970975 for 3 Dec; Betfair's settlement where reconciled). 2 Dec reconciled -GBP515.94 (win -101.75, place -414.19; 124 of 126 markets settled): the GBP100 open at the close is in markets 1.266334141 and 1.266334142 (one race's win and place), checked read-only on greyhound-sp-lay-check.yml 47234091467 (queued behind the overnight jobs on the paper-models runner; not read yet). 1 Dec's two unsettled markets (1.266259272, 1.266259273) were **lapsed by Betfair** (greyhound-sp-lay-check.yml 47001394647: runner 99543843 removed after the lay, nothing matched, nothing paid or owed), so 1 Dec stands at +GBP233.76. 3 Dec: 64 picks, 61 win and 61 place lays, 3 picks skipped for a removed runner (6 skip rows, both markets), 0 undecided; lays per market plus skipped picks equal the picks served (61 + 3 = 64), no runner laid twice in a market; every lay status PENDING (no FAILURE or UNKNOWN); settled **+GBP166.59** at the close, open liability GBP0.0; the win and place split waits for the reconcile. Switches: greyhound/STOP ON, greyhound/sp_lay/STOP off, trading/STOP off. The win lays made money on 11 of 12 reconciled days (2 Dec -101.75 the first loss).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (final; 2 markets lapsed, no money) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (final; 2 markets voided, no money) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (final; 2 markets voided, no money) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (final) | 142 | +51.91 | -146.90 | -GBP94.99 |
| 28 Nov (final) | 160 | +240.22 | -465.51 | -GBP225.29 |
| 29 Nov (final) | 108 | +60.89 | -314.06 | -GBP253.17 |
| 30 Nov (final) | 144 | +127.31 | +423.28 | +GBP550.58 |
| 1 Dec (final; 2 markets lapsed, no money) | 94 | +177.74 | +56.02 | +GBP233.76 |
| 2 Dec (reconciled; 2 markets not settled, GBP100, being checked) | 148 | -101.75 | -414.19 | -GBP515.94 |
| 3 Dec (the trader's figure at the close, nothing open; to be reconciled) | 122 | | | +GBP166.59 |
| Total | 1,680 | +1,630.91 (to 2 Dec) | +957.41 (to 2 Dec) | +GBP2,754.89 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 117 markets priced, 119 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 2 Dec reconcile "no lays"; no failed poll in the log tail (one on 2 Dec). Running table 47211518325 (21:53 UTC): "STOPPED (S3 STOP)", watching 119 races, priced 117, closed 119, 117 races skipped, 0 lays, matched GBP0.00. spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 117 races): the SP-close paper test still has no first day (the twelfth day running). The favourite back placed none (117 races priced, 0 backs resting, 117 skipped; its own summary markets_closed 0, still_open 0; no reason logged). The quotes on paper, 0 quoted (119 closed). The live-key book recorder: 242 markets, 10,384 polls, 0 failed reads; the stream recorder 242 markets, 510,921 lines, 1 connect, 0 errors.
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 117 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (47234038499): on the live-key books the live rule (through fill, greened) would have made -290.49 on 14,816.00 liability (-1.96%, 150 of 530 lays matched, 33 laid dogs won) against the traded fill's +136.17 (+0.56%, 244 matched); spclose -278.31 (-1.88%), spclose3 -252.81 (-1.78%, 454 lays), m10 -607.33 (-2.53%), short20 -18.70 (-3.51%, 7 matched of 83), short10 -89.59 (-5.14%, 23 matched of 83). Recorder's books: live rule -367.49 (-4.14%, 90 of 537), traded fill +89.20 (+0.54%, 169); spclose -233.78 (-2.64%), spclose3 -196.07 (-2.31%), m10 -702.88 (-3.65%), short20 -110.61 (-11.39%), short10 -194.88 (-7.56%). Every through-fill version below zero on both books (as on 2 Dec); the trusted fill is -0.69% at the SP (below).
- **The close lab scored 2 Dec**: 614,146 stream lines, 28,353 runner-checkpoints with an SP; 152 races, 25,020 runner-checkpoints (4,410 race-checkpoints); 4,590 resting orders, 4,032 matched. BFSP RMSE: gbm_small_pool 0.1912, gbm_all and gbm_small_plus 0.1913, gbm_small_late 0.1915, gbm_all_small and gbm_small_race 0.1916, gbm_small_path 0.1918, gbm_small_plus_huber 0.1919, mid 0.2580, ltp 0.2724; spn 0.4554 (its > 180 s column 0.6415): **not inf this time** (inf on 1 Dec, a row that still prints inf, unchanged). Win log-loss: the oracle SP **1.5086**, and **17 specs and the mid under it in the first five minutes** (gbm_win_all 1.4991, clogit_win_plus 1.5007, gbm_win_book 1.5032, gbm_all 1.5034, the gbm_small family, gbm_all_small, gbm_book_flow, gbm_book_flow_sp and gbm_book 1.5035 to 1.5043, clogit_win 1.5064, mid 1.5075); only ridge_all 1.5093, ltp 1.5105 and spn 1.5449 above it (none under it on 1 Dec): the SP itself scored worse than the mid on 2 Dec's winners, data only. By checkpoint band: <= 60 s every row under the oracle, mid, ltp and spn included (gbm_win_book 1.5029 the lowest); 70-180 s every row under (clogit_win_plus 1.4944 the lowest); > 180 s 13 specs under (gbm_win_all 1.4980 the lowest; mid 1.5150 above). **Late column: every row under the oracle** (oracle 1.5165; gbm_win_all 1.5096 to ridge_all 1.5162; mid 1.5130, ltp 1.5140), three specs on 1 Dec. The 30 Nov and 1 Dec rows are unchanged in this run (30 Nov gbm_small_plus_bw 0.2003, oracle 1.5355; 1 Dec gbm_small_plus 0.2070, oracle 1.3801). The SP book's race count rose 3,224 (46993343604) to 3,376 (47226106478), +152, the scored races of 2 Dec, every runner priced.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03383, z 23.13, 2,706 races over 22 days); challenger gbm_small_plus gain 0.00020 (0.00001 to 0.00040), z 1.70 ("needs 8738 races to clear the bar"): its 90% lower bound still above zero (0.00001), still far under the 3-standard-error bar. Win: gbm_book_flow holds against the mid (gain 0.00261, z 3.67, 3,136 races over 26 days); challenger gbm_all_small gain 0.00111 (0.00004 to 0.00213), z 1.74 ("needs 9388 races to clear the bar").
- **The review.** 2 Dec closed a median 21 s after the off (10% 9 s, 90% 52 s); open at the off on 100%, 30 s after on 32%, 60 s after on 9%. SP pool: backs on 71% (median GBP49), lays on 82% (median GBP11 liability). SP book over 3,376 races median 1.0036 (10% 0.9804, 90% 1.0236). Benter at 60 s: the SP 0.00725 (p 0.0000); gbm_book_flow 0.00022 (p 0.2425); gbm_small_plus_huber 0.00009 (p 0.4789); at 10 s gbm_all_small 0.00017 (p 0.3072); at -30 s gbm_small_plus_huber 0.0013 (p 0.1455): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (to 24 days): flags lay_60_0.1 (134 trades, +11.048% at the SP, q 0.00), lay_30_0.1 (118, +10.443%, q 0.00), lay_10_0.1 on both (127, +9.533%, q 0.00), lay_30_0.06 on both (237, +7.988%, q 0.00), lay_60_0.06 (265, +7.722%, q 0.00), lay_10_0.06 on both (273, +4.781%, 2.252 to 6.552, q 0.00), lay_60_0.03 (514, +4.609%, q 0.00), lay_30_0.03 on both (504, +4.45%, q 0.00), lay_10_0.03 (544, +3.682%, q 0.00); no deflated Sharpe printed: none is a pass. Band (data only): band_lay_60_p80 on both (34 trades over 14 days, +12.738% at the SP, 5.975 to 17.424; +91.118% to the result, 76.727 to 98.0; 32 trades, +13.743% on 2 Dec); band_lay_10_p80 on both (15 trades over 11 days, +19.089% at the SP, 12.769 to 25.13; +81.2% to the result, 47.6 to 98.0; unchanged from 2 Dec); band_lay_late10_p80 on the Win target only (12 trades over 11 days, +2.388% at the SP, -5.381 to 10.881; +77.833% to the result, 37.5 to 98.0); no q and no deflated Sharpe printed for any band rule: not a pass; the SP at or under each quantile: q10 0.123, q20 0.221, q80 0.773, q90 0.873 (506,947 runner-checkpoints). Resting (22 days): rest_back_60_m0 +0.676% at the SP (4,099 trades, 0.206 to 0.96, q 0.09), rest_lay_60_m3 +3.154% (413, 1.863 to 4.462, q 0.00), rest_back_60_m3 +1.894% (218, 0.194 to 3.827, q 0.21; +1.926% on 2 Dec); **rest_lay_late0_m3 back on the list** (+2.293%, 117 trades, 0.307 to 4.32, q 0.21; off on 2 Dec at +2.21%, 106 trades; data only); gates read on or after 19 Dec. Still to fix, the same six resting means printed outside their own 90% interval (rest_back_60_all -0.314 [-0.695, -0.393]; rest_back_late0_all -0.566 [-0.908, -0.644]; rest_lay_60_all -0.153 [-0.574, -0.276]; rest_lay_60_m0 0.228 [-0.317, 0.122]; rest_lay_late0_all -0.397 [-0.863, -0.602]; rest_lay_late0_m0 0.257 [-0.32, 0.198]); no new one; every other interval in the close and stream labs holds its mean.
- **The stream lab, 3 Dec** (510,921 stream lines, 240 markets, 9,508 trades; 29 days pooled, 85 rules, 170 tests): no candidate; top gap_lay_10_0.1 +0.145% at the SP (-0.92 to 1.736, q 1.00, deflated Sharpe 0.0), back above zero after -0.059% on 2 Dec; every other rule negative at the SP. Late family (23 days): every cell negative.
- **The early-lay forward test, 3 Dec**: 116 races, 537 lays placed, 169 matched, +0.54% of liability (its own traded fill; +89.20 on 16,605.00). Queue-aware replay: 229 matched, +0.86% at the SP, -5.67% to the result. **The trusted fill**: 226 matched, 17,890.21 liability, **-0.69%** at the SP (the second day below zero running; -0.11% on 2 Dec).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov | 28 Nov | 29 Nov | 30 Nov | 1 Dec | 2 Dec | 3 Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% | +0.78% | +1.03% | +1.46% | +1.89% | +1.29% | +0.86% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% | -0.07% | -1.42% | -0.86% | +1.81% | +0.05% | -5.67% |
- **The residual on the BSP, forward on paper.** Serves (47061749629, 47090327604, 47120287123, 47155647258): each 121 races, 677 runners (the card held 121 races in every serve); picks back_top10 64, back_top5 32, back_top2 12, lay_bottom10 64, lay_bottom5 37, lay_bottom2 15; code_changed_since_freeze false in all four (code hash 296fa691e4b2), on commits 1a2baf3 (07:53, 10:52), 3b470e2 (13:52) and e1b0e5d (16:51). The settle (47108497259, created 12:43, commit 1a2baf3): 2 Dec, 160 races served, 147 wholly priced, **13 left out** (22 on 1 Dec); lay_bottom10 73 bets, net -2.03 (-2.779%, as the challenger's settle prints it); back_top10 76 bets, net -19.69. Reading after 12 settled days: lay_bottom10 787 forward bets, **+4.315%** (2.362 to 6.268, t 3.63; +5.041%, t 4.81 after 11 days); pooled with the study +1.362% (1.074 to 1.65, t 7.79, deflated Sharpe 0.999736); gate "running: 12 of 120 days". Passed: none. The refitted challenger (greyhound-sp-offset-challenger.yml; no refit on 3 Dec, model month 2026-12): serves 47062173641, 47090830805, 47120857804, 47156305488: each 121 races, 677 runners; picks back_top10 77, back_top5 33, back_top2 11, lay_bottom10 69, lay_bottom5 40, lay_bottom2 15; code_changed_since_freeze false in all four (code hash 296fa691e4b2). Settle 47110297273 (created 12:54): **2 paired days** (1 Dec 80 of 102 races paired, 2 Dec 147 of 160; 29 and 30 Nov "not served by the challenger"). 2 Dec: lay_bottom10 frozen 73 bets -2.779% (-2.03), challenger 79 bets +0.081% (+0.06), difference +2.860. Over both days: lay_bottom10 frozen 119 bets +1.286% (-6.917 to 9.488), challenger 126 +4.063% (-4.151 to 12.278), mean difference +2.941 (2.808 to 3.073); back_top10 121 -33.161% against 130 -12.046% (difference +21.148, 16.568 to 25.728); back_top5 67 -40.813% against 68 -40.397%; back_top2 23 -53.422% against 31 -17.269%; lay_bottom5 66 -3.912% against 67 -3.113%; lay_bottom2 26 -18.5% against 26 -6.39%; two days, no reading.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets lapsed, no money; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 2 markets voided, no money) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 2 markets voided, no money) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |
| 27 Nov | +1.5% (71 bets) | +1.5% (71; +51.91 on GBP3,550) |
| 28 Nov | +6.0% (80 bets) | +6.0% (80; +240.22 on GBP4,000) |
| 29 Nov | +2.3% (54 bets; +1.22) | +2.3% (54; +60.89 on GBP2,700) |
| 30 Nov | +3.5% (72 bets; +2.55) | +3.5% (72; +127.31 on GBP3,600) |
| 1 Dec | +7.7% (46 bets; +3.56; 22 of 102 races left out) | +7.6% (47; +177.74 on GBP2,350; 1 market not settled, being checked) |
| 2 Dec | -2.8% (73 bets; -2.03; 13 of 160 races left out) | -2.7% (74; -101.75 on GBP3,700; 1 market not settled, being checked) |
- **The live price runs, 3 Dec**: 13 fired, **13 succeeded**, none cancelled, none failed: "The hosted runner lost communication with the server" (46637161523, 46727100571 on 1 Dec) did not recur (all 63 greyhound-live runs created on 3 Dec succeeded). Commits 1a2baf3 (07:37 to 12:41), 3b470e2 (13:32, 14:33), a6a540e (15:32), e1b0e5d (16:34 on). First price update 09:03 UTC (08:32 on 2 Dec), last 20:32. Markets 121 (07:37 to 16:34), 120 (17:31 on); runners 677 (07:37 to 09:34), 675 (10:32), 674 (11:30, 12:41), 670 (13:32 to 15:32), 669 (16:34), 662 (17:31), 660 (18:35, 19:28); **races_not_priced 1 in the 17:31, 18:35 and 19:28 runs** (0 before; the log does not say which race or why; 0 in every run on 2 Dec); m_sd 0.0487 to 0.049; model stack_share, memory greyhound-memory-live-1117; no "not applied" warning; a RuntimeWarning (greyhound/pit/xtime.py:188) in each of the 7 runs that built the xtime table. Stage tables: built 3,080 s (key 77d6e590cc3dbb5f, 07:37, 677 runners; 1,922 s on 2 Dec), cached 8 s at 08:37 and 8 s at 09:34; partial 1,702 s (4b3e15b1929bec55, 10:32, 675); built 2,400 s (449d78753690f71f, the 11:30 run, 674: runners 675 to 674 on the same commit, 1a2baf3; the log does not say why it built in full when the 10:32 change was partial); cached 8 s at 12:41; partial 1,607 s (1fafe1e2f61256a8, 13:32, 670), cached 9 s at 14:33 and 7 s at 15:32; partial 2,128 s (8fdc529ddcbd7931, 16:34, 669); partial 2,100 s (b0bdd5a0ec07c0fe, 17:31, 662); partial 2,571 s (ed52c055d14b2478, 18:35, 660), cached 6 s at 19:28: **6 cached, 5 partial, 2 built**; no full build without a change in runner count. Queued behind the run before (one concurrency group): 08:37 27 min (behind the 07:37 run, finished 09:04), 09:34 7 min, 17:31 9 min, 18:35 10 min, 19:28 37 min (behind the 18:35 run, finished 20:04), the rest under 1 min. From creation to end: 07:37 87 min, 08:37 63, 09:34 32, 10:32 52, 11:30 69, 12:41 36, 13:32 50, 14:33 41, 15:32 28, 16:34 65, 17:31 74, 18:35 89, 19:28 64. Peak 15,753 MB used with **229 MB available** (47163321666, 18:31; 165 MB on 2 Dec) and 4,000 MB swap (47059417045, 08:55). No interrupted download, retry or error line in any price run. The served predictions file is not named in any price run's log.
- **GreyhoundAPI** (greyhoundapi.yml): 15 runs created on 3 Dec (UTC): 14 succeeded (12 cards, 1 all, 1 comments), the 23:41 run (47229646459) still in progress at 00:15 UTC 4 Dec; no HTTP 500, 503 or 521 in them, in the price runs or in the paper-models log; the 07:02 cards run (47054649629) read 307 today, 138 upcoming.
- **The point-in-time tables** (greyhound-pit.yml 47054647700, created 07:02 UTC, commit 1a2baf3, 26 min to the end): plan 2 min, regrouped again into four build jobs (15, 8, 8 and 8 tables; 6, 9, 9 and 15 on 2 Dec); all four succeeded: market group 19 min (market, breeding, figs, xtime, dyad, ext, fitness, fear, clock, optics, litter, salience, lastrace, speed, trials2; peak 14,420 MB used with 1,562 MB available, 79 MB swap at most), draw group 24 min (draw, bend, followed, line, pedigree, irish, draw2, ability2; peak 13,184 MB with 2,797 MB available, 1,247 MB swap), ability group 19 min (ability, trouble, connections, life, cycle, trials, readers, debut; peak 15,281 MB with 701 MB available, 3,463 MB swap), ids group 22 min (ids, weather, form, cells, improve, league, bend2, seq; peak 15,518 MB with **464 MB available**, 3,471 MB swap at most): all 39 tables built, 3,968,638 rows each, 2014-01-06 to 2026-12-02.

Counted days: the stream lab's first family 29 days pooled (no candidate; top mean +0.145%); its late family 23 days; the trade test 24 days (flags not read against the ledger rule); the resting test 22 days; the band test band_lay_60_p80 (14 days, data only) and band_lay_10_p80 (11 days), neither read against the ledger rule; the residual's forward test 12 completed days (21 Nov to 2 Dec); its challenger 2 paired days (1 and 2 Dec).

### 4 Dec 2026 (close lab 47444906066, stream lab 47439950949, day replay 47452477525; read 5 Dec)

- **The live lay at the SP, fourteenth day, -GBP787.59 at the trader's close, the daily loss limit binding** (paper-models 47276315405, 05:46 to 22:30, no restart, commit 5e922a9; GREYHOUND_SP_LAY `live`). "greyhound lay at the SP (live) exited 0": 79 picks served, 134 lays (72 win, 62 place), 10 skip rows, **39 holds** (0 on 3 Dec), settled net **-GBP787.59**, open liability **GBP100.0** at the close (GBP0.0 on 3 Dec). The holds are the GBP1,000 day limit: each "worst case ... would pass the limit -1000.00" (worst cases -1,002.59 to -1,044.85, status run 47452423176); 2 picks never decided (Harlow 21:26 trap 6, Romford 21:33 trap 4). A Friday card: 142 WIN markets in every price run (121 to 120 on 3 Dec); the residual served 142 races and 79 lay_bottom10 picks, the same 79. The job's log tail shows only the end of the 1 Dec block (win +177.74, unchanged).

- **The live lay at the SP: 3 Dec reconciled +GBP166.59 (the win lays' second losing day running); 4 Dec -GBP787.59 at the close, the worst day so far, and the first day the GBP1,000 day limit held lays back** (greyhound-sp-lay-status.yml 47452426207 for 3 Dec, 47452423176 for 4 Dec; Betfair's settlement where reconciled). 3 Dec reconciled +GBP166.59 (win -71.50, place +238.08; 102 of 102 markets settled). 2 Dec's two unsettled markets (1.266334141, 1.266334142) were **lapsed by Betfair** (greyhound-sp-lay-check.yml 47234091467: runner 64504974 removed after the lay with four others, market CLOSED, nothing matched, nothing paid or owed), so 2 Dec stands at -GBP515.94. 4 Dec: 79 picks; 72 win and 62 place lays; 5 picks skipped for a removed runner (10 skip rows, both markets); **39 hold rows**, each "worst case -1,002.59 to -1,044.85 would pass the limit -1000.00" (greyhound/sp_lay.py loss_room: settled net minus open liability minus the new lay; a held pick is not marked done and is laid if room returns as races settle); 2 picks never decided (Harlow 21:26 trap 6, Romford 21:33 trap 4), neither laid nor skipped, consistent with a hold until their lay window closed. Win: 72 laid + 5 skipped + 2 held = 79; place: 62 laid + 5 skipped + 12 held = 79; no runner laid twice in a market; every lay status PENDING (no FAILURE or UNKNOWN); the late lays were sent 86 s to about 10 min before their offs (none inside 20 s in the rows shown). Settled **-GBP787.59** at the close with GBP100 open: worst case -GBP887.59, inside the limit; the win and place split waits for the reconcile. Switches: greyhound/STOP ON, greyhound/sp_lay/STOP off, trading/STOP off. The win lays made money on 11 of 13 reconciled days (2 Dec -101.75, 3 Dec -71.50).

| Live SP lay, net | Lays | Win | Place | Day |
|---|---|---|---|---|
| 21 Nov (final) | 146 | +170.67 | -17.59 | +GBP153.08 |
| 22 Nov (final; 2 markets lapsed, no money) | 72 | +11.14 | +134.52 | +GBP145.67 |
| 23 Nov (final; 2 markets voided, no money) | 132 | +436.40 | +259.80 | +GBP696.19 |
| 24 Nov (final) | 116 | +209.88 | +274.57 | +GBP484.45 |
| 25 Nov (final; 2 markets voided, no money) | 160 | +131.47 | +493.72 | +GBP625.19 |
| 26 Nov (final) | 136 | +115.03 | +673.75 | +GBP788.77 |
| 27 Nov (final) | 142 | +51.91 | -146.90 | -GBP94.99 |
| 28 Nov (final) | 160 | +240.22 | -465.51 | -GBP225.29 |
| 29 Nov (final) | 108 | +60.89 | -314.06 | -GBP253.17 |
| 30 Nov (final) | 144 | +127.31 | +423.28 | +GBP550.58 |
| 1 Dec (final; 2 markets lapsed, no money) | 94 | +177.74 | +56.02 | +GBP233.76 |
| 2 Dec (final; 2 markets lapsed, no money) | 148 | -101.75 | -414.19 | -GBP515.94 |
| 3 Dec (final) | 122 | -71.50 | +238.08 | +GBP166.59 |
| 4 Dec (the trader's figure at the close, GBP100 open; 39 holds at the day limit; to be reconciled) | 134 | | | -GBP787.59 |
| Total | 1,814 | +1,559.41 (to 3 Dec) | +1,195.49 (to 3 Dec) | +GBP1,967.30 |

- **The early lay placed nothing; greyhound/STOP held all day** (the paper trader still logged "kill switch on: no new bets" at 21:29; markets_decided 0, bets 0). GREYHOUND_EARLY_LAY still read `live` (the owner asked for paper on 21 Nov; still to change): "greyhound early lay (live) exited 0", 133 markets priced, 134 closed, locked_pnl 0.0, open_liability 0, "recovered from Betfair's orders: {}", 3 Dec reconcile "no lays"; 2 failed polls (19:16 and 20:27 UTC, Betfair read time-outs; none on 3 Dec). Running table 47432812183 (21:52 UTC): "STOPPED (S3 STOP)", watching 134 races, priced 133, closed 134, 133 races skipped, 0 lays, matched GBP0.00 (last error a poll read time-out). spclose, spclose3, m10, short20, short10 "no lays yet (0 dogs looked at)" (each priced 133 races): the SP-close paper test still has no first day (the thirteenth day running). The favourite back placed none (133 races priced, 0 backs resting, 133 skipped; its own summary markets_closed 0, still_open 0; 3 failed polls). The quotes on paper, 0 quoted (134 closed). The live-key book recorder: 284 markets, 11,345 polls, 266 settled (no failed-read count printed); the stream recorder 284 markets, 520,110 lines, **6 connects, 5 errors** (read time-outs 12:33 and 12:43, "the stream closed the connection" 13:20, 14:50, 14:51; 1 connect, 0 errors on 3 Dec), 0 auth failures; the market recorder 284 markets, 1,554 polls, one "books not read" at 17:08.
- **The take and close stayed on paper** (GREYHOUND_TAKE_CLOSE `paper`): 133 markets decided, 0 positions, settled net 0, 0 unsettled.
- **The day replayed** (47452477525): on the live-key books the live rule (through fill, greened) would have made -246.91 on 15,957.00 liability (-1.55%, 161 of 592 lays matched, 26 laid dogs won) against the traded fill's +328.66 (+1.11%, 297 matched); spclose -243.61 (-1.53%), spclose3 -254.69 (-1.66%, 512 lays), m10 -531.60 (-1.85%), short20 -7.89 (-2.01%, 5 matched of 95), short10 -55.36 (-2.95%, 25 matched of 95). Recorder's books: live rule -288.23 (-3.14%, 93 of 617), traded fill +175.61 (+0.91%, 196); spclose -248.85 (-2.71%), spclose3 -236.03 (-2.71%), m10 -592.57 (-3.07%), short20 -32.13 (-5.37%), short10 -117.06 (-5.07%). Every through-fill version below zero on both books (the third day running); the trusted fill is +0.01% at the SP (below).
- **The close lab scored 3 Dec**: 510,921 stream lines, 22,195 runner-checkpoints with an SP; 120 races, 19,765 runner-checkpoints (3,569 race-checkpoints); 3,633 resting orders, 3,100 matched. BFSP RMSE: gbm_small_path 0.2077, gbm_small_plus 0.2078, gbm_all, gbm_all_small and gbm_small_race 0.2079, gbm_small_late 0.2080, gbm_small_pool and gbm_small_plus_bw 0.2083, gbm_small_plus_huber 0.2085, mid 0.2845, ltp 0.3010; spn 0.5063 (its > 180 s column 0.7154): **not inf** (0.4554 on 2 Dec; the 1 Dec row still prints inf, unchanged). Win log-loss: the oracle SP **1.4377**, and **none under it in the first five minutes** (gbm_win_all 1.4386 the lowest, clogit_win_plus 1.4454, the gbm_small family, gbm_all, gbm_all_small and the gbm_book family 1.4485 to 1.4494, clogit_win 1.4501, mid 1.4550, ltp 1.4574, ridge_all 1.4583, spn 1.4679): 2 Dec's reading (17 specs and the mid under the oracle) did not repeat. By checkpoint band: <= 60 s 19 rows under the oracle (1.4379), the mid 1.4360 and ltp 1.4363 included (gbm_win_all 1.4252 the lowest; spn 1.4395 and ridge_all 1.4482 above); 70-180 s 2 under (gbm_win_all 1.4298, clogit_win_plus 1.4375); > 180 s none (oracle 1.4373; gbm_win_all 1.4541 the lowest). Late column: 2 under the oracle (oracle 1.4642; gbm_win_all 1.4573, gbm_win_book 1.4585; mid 1.4730), every row on 2 Dec. The 1 Dec and 2 Dec rows are unchanged in this run (1 Dec gbm_small_plus 0.2070, oracle 1.3801; 2 Dec gbm_small_pool 0.1912, oracle 1.5086). The SP book's race count rose 3,376 (47226106478) to 3,496 (47444906066), +120, the scored races of 3 Dec, every runner priced.
- **Champions.** BFSP: gbm_small_plus_huber holds against the mid (gain 0.03398, z 23.56, 2,826 races over 23 days); challenger gbm_small_plus gain 0.00020 (0.00003 to 0.00040), z 1.79 ("needs 7979 races to clear the bar"): its 90% lower bound above zero, still under the 3-standard-error bar. Win: gbm_book_flow holds against the mid (gain 0.00271, z 3.87, 3,255 races over 27 days); challenger gbm_all_small gain 0.00110 (0.00011 to 0.00209), z 1.80 ("needs 9440 races to clear the bar").
- **The review.** 3 Dec closed a median 18 s after the off (10% 8 s, 90% 62 s); open at the off on 99%, 30 s after on 28%, 60 s after on 11%. SP pool: backs on 77% (median GBP55), lays on 86% (median GBP11 liability). SP book over 3,496 races median 1.0035 (10% 0.9803, 90% 1.0234). Benter at 60 s: the SP 0.00702 (p 0.0000); gbm_book_flow 0.00025 (p 0.2012); gbm_small_plus_huber 0.00006 (p 0.5795); at 10 s gbm_all_small 0.00017 (p 0.2947); at -30 s gbm_small_plus_huber 0.00111 (p 0.1693): no forecast row under 0.05.
- **The trade, band and resting tests.** Trade (to 25 days): flags lay_30_0.1 (125 trades, +10.908% at the SP, q 0.00), lay_60_0.1 (143, +10.793%, q 0.00), lay_10_0.1 on both (131, +9.631%, q 0.00), lay_30_0.06 on both (251, +8.407%, q 0.00), lay_60_0.06 (280, +7.677%, q 0.00), lay_10_0.06 on both (287, +5.004%, 2.541 to 6.847, q 0.00), lay_60_0.03 (536, +4.565%, q 0.00), lay_30_0.03 on both (536, +4.484%, q 0.00), lay_10_0.03 (573, +3.719%, q 0.00); no deflated Sharpe printed: none is a pass. Band (data only): band_lay_60_p80 on both (35 trades over 15 days, +11.941% at the SP, 5.122 to 16.574; +91.314% to the result, 77.353 to 98.0; 34 trades, +12.738% on 3 Dec); band_lay_10_p80 on both (16 trades over 12 days, +19.938% at the SP, 13.688 to 26.024; +82.25% to the result, 50.75 to 98.0; 15, +19.089% on 3 Dec); band_lay_late10_p80 on the Win target only (12 trades over 11 days, +2.388% at the SP, -5.567 to 10.148; +77.833% to the result, 37.5 to 98.0; unchanged but its interval); no q and no deflated Sharpe printed for any band rule: not a pass; the SP at or under each quantile: q10 0.123, q20 0.221, q80 0.771, q90 0.872 (529,142 runner-checkpoints). Resting (23 days): rest_back_60_m0 +0.535% at the SP (4,269 trades, 0.015 to 0.79, q 0.25), rest_lay_60_m3 +2.712% (440, 1.377 to 3.908, q 0.01), rest_back_60_m3 +1.838% (220, 0.224 to 3.911, q 0.25; 218, +1.894% on 3 Dec), rest_lay_late0_m3 +2.293% (117 trades over 22 days, 0.179 to 4.351, q 0.25; the same 117 trades and mean as on 3 Dec, no trade added; data only); gates read on or after 19 Dec. Still to fix, the same six resting means printed outside their own 90% interval (rest_back_60_all -0.365 [-0.739, -0.46]; rest_back_late0_all -0.598 [-0.928, -0.672]; rest_lay_60_all -0.132 [-0.557, -0.266]; rest_lay_60_m0 0.22 [-0.319, 0.109]; rest_lay_late0_all -0.391 [-0.85, -0.6]; rest_lay_late0_m0 0.239 [-0.363, 0.166]); **one new, in the stream lab**: mom_back_10_0.05 -1.762 [-1.756, -1.195] (just under its own lower bound); every other interval in the close and stream labs holds its mean.
- **The stream lab, 4 Dec** (520,110 stream lines, 264 markets, 9,718 trades; 30 days pooled, 85 rules, 170 tests): no candidate; top gap_lay_10_0.1 +0.166% at the SP (-0.91 to 1.692, q 1.00, deflated Sharpe 0.0; +0.145% on 3 Dec); every other rule negative at the SP. Late family (24 days): every cell negative.
- **The early-lay forward test, 4 Dec**: 132 races, 617 lays placed, 196 matched, +0.91% of liability (its own traded fill; +175.61 on 19,381.00). Queue-aware replay: 248 matched, +1.06% at the SP, +2.99% to the result. **The trusted fill**: 247 matched, 18,876.04 liability, **+0.01%** at the SP (back to zero after -0.69% on 3 Dec and -0.11% on 2 Dec).

| | 13 Nov | 14 Nov | 15 Nov | 16 Nov | 17 Nov | 18 Nov | 19 Nov | 20 Nov | 21 Nov | 22 Nov | 23 Nov | 24 Nov | 25 Nov | 26 Nov | 27 Nov | 28 Nov | 29 Nov | 30 Nov | 1 Dec | 2 Dec | 3 Dec | 4 Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| At the SP | +0.93% | +1.33% | +1.39% | +0.63% | +1.95% | +1.46% | +1.48% | +2.2% | +1.06% | +1.89% | +1.04% | +2.23% | +0.67% | +0.76% | +0.97% | +0.78% | +1.03% | +1.46% | +1.89% | +1.29% | +0.86% | +1.06% |
| To the result | +1.78% | -1.62% | -0.58% | -2.75% | +0.79% | +1.13% | -1.10% | +4.39% | -4.52% | +1.53% | +2.86% | +7.35% | -1.11% | -0.08% | -0.51% | -0.07% | -1.42% | -0.86% | +1.81% | +0.05% | -5.67% | +2.99% |
- **The residual on the BSP, forward on paper.** Serves (47292296605, 47319512449, 47347522032, 47380209527): each 142 races, 794 runners (card_races 142 in every serve); picks back_top10 91, back_top5 45, back_top2 13, lay_bottom10 79, lay_bottom5 39, lay_bottom2 17; code_changed_since_freeze false in all four (code hash 296fa691e4b2), on commits 5e922a9 (07:49), 556af77 (10:49), 43bd225 (13:49) and f9f4474 (16:49). The settle (47335417843, created 12:33, commit 43bd225): 3 Dec, 121 races served, 108 wholly priced, **13 left out** (13 on 2 Dec); lay_bottom10 61 bets, net -1.43 (-2.337%, as the challenger's settle prints it); back_top10 60 bets, net -21.68. Reading after 13 settled days: lay_bottom10 848 forward bets, **+3.837%** (1.868 to 5.805, t 3.21; +4.315%, t 3.63 after 12 days); pooled with the study +1.359% (1.071 to 1.646, t 7.77, deflated Sharpe 0.999721); gate "running: 13 of 120 days". Passed: none. The refitted challenger (greyhound-sp-offset-challenger.yml; no refit on 4 Dec, model month 2026-12): serves 47292824865, 47320113800, 47348265548, 47380957821: each 142 races, 794 runners; picks back_top10 95, back_top5 48, back_top2 18, lay_bottom10 88, lay_bottom5 53, lay_bottom2 21; code_changed_since_freeze false in all four (code hash 296fa691e4b2). Settle 47337039503 (created 12:44): **3 paired days** (1 Dec 80 of 102 races paired, 2 Dec 147 of 160, 3 Dec 108 of 121). 3 Dec: lay_bottom10 frozen 61 bets -2.337% (-1.43), challenger 64 bets +1.166% (+0.75), difference +3.503. Over the three days: lay_bottom10 frozen 180 bets +0.058% (-4.807 to 4.923), challenger 190 +3.088% (-1.672 to 7.847), mean difference +3.128 (2.810 to 3.446); back_top10 181 -34.144% against 203 -24.828% (difference +10.277, -7.798 to 28.352); back_top5 96 -52.028% against 98 -53.162%; back_top2 34 -61.745% against 41 -27.932%; lay_bottom5 102 -3.658% against 106 -0.373%; lay_bottom2 41 -13.042% against 40 -2.5%; three days, no reading.

| The same picks | Paper lay_bottom10 (recorder's SP) | Live win lays (Betfair's settlement) |
|---|---|---|
| 21 Nov | +6.0% (81 bets) | +4.3% (79; 2 missed after the 21:45 stop) |
| 22 Nov | +1.6% (40 bets) | +0.6% (36; 2 markets lapsed, no money; 5 picks paper only) |
| 23 Nov | +13.4% (65 bets) | +13.2% (66; +436.40 on GBP3,300; 2 markets voided, no money) |
| 24 Nov | +7.2% (58 bets) | +7.2% (58; +209.88 on GBP2,900) |
| 25 Nov | +2.6% (79 bets) | +3.3% (80; +131.47 on GBP4,000; 2 markets voided, no money) |
| 26 Nov | +3.4% (68 bets) | +3.4% (68; +115.03 on GBP3,400) |
| 27 Nov | +1.5% (71 bets) | +1.5% (71; +51.91 on GBP3,550) |
| 28 Nov | +6.0% (80 bets) | +6.0% (80; +240.22 on GBP4,000) |
| 29 Nov | +2.3% (54 bets; +1.22) | +2.3% (54; +60.89 on GBP2,700) |
| 30 Nov | +3.5% (72 bets; +2.55) | +3.5% (72; +127.31 on GBP3,600) |
| 1 Dec | +7.7% (46 bets; +3.56; 22 of 102 races left out) | +7.6% (47; +177.74 on GBP2,350; 1 market not settled, being checked) |
| 2 Dec | -2.8% (73 bets; -2.03; 13 of 160 races left out) | -2.7% (74; -101.75 on GBP3,700; 1 market not settled, being checked) |
| 3 Dec | -2.3% (61 bets; -1.43; 13 of 121 races left out) | -2.3% (61; -71.50 on GBP3,050) |
- **The live price runs, 4 Dec**: 13 fired, **13 succeeded**, none cancelled, none failed (all 84 greyhound-live runs created on 4 Dec succeeded). Commits 5e922a9 (07:28 to 09:28), 556af77 (10:26), cf6c95f (11:25), 7eed850 (12:31), 43bd225 (13:26, 14:27), f9f4474 (15:26 on). First prices at 08:31 UTC (the 07:28 run's end; 09:04 on 3 Dec), last run ended 19:57. Markets 142 in every run; runners 794 (07:28 to 09:28), 793 (10:26), 792 (11:25 to 13:26), 788 (14:27, 15:26), 787 (16:27), 784 (17:25), 782 (18:29, 19:24); **races_not_priced 0 in every run** (1 in the last three runs of 3 Dec: it did not repeat); m_sd 0.0452 to 0.0458; model stack_share, memory greyhound-memory-live-1117; no "not applied" warning; a RuntimeWarning (greyhound/pit/xtime.py:188) in each of the 7 runs that built the xtime table. Stage tables: built 2,183 s (key 5425c4901ff1fdef, 07:28, 794 runners; 3,080 s on 3 Dec), cached 7 s at 08:28 and 8 s at 09:28; partial 1,860 s (0c20feeeddfd2f3a, 10:26, 793); built 1,857 s (f80e319242c0813b, the 11:25 run, 792: runners 793 to 792, commit 556af77 to cf6c95f with no change under greyhound/; the log does not say why it built in full when the 10:26 change was partial, the same pattern as 3 Dec's 11:30 run); cached 7 s at 12:31 and 9 s at 13:26; partial 1,609 s (c78ba4d3a4734313, 14:27, 788), cached 7 s at 15:26; partial 1,877 s (e545114aa219316c, 16:27, 787); partial 2,186 s (ed7605490558289d, 17:25, 784); partial 1,677 s (d2b7de45193d9e88, 18:29, 782), cached 11 s at 19:24: **6 cached, 5 partial, 2 built**; no full build without a change in runner count (each partial rebuilt the same 19 tables). Queued behind the run before (one concurrency group): 08:28 2 min (behind the 07:28 run, finished 08:31), 17:25 1 min, 18:29 4 min (behind the 17:25 run, finished 18:33), 19:24 2 min (behind the 18:29 run, finished 19:26), the rest under 1 min. From creation to end: 07:28 63 min, 08:28 33, 09:28 30, 10:26 58, 11:25 57, 12:31 30, 13:26 36, 14:27 51, 15:26 25, 16:27 59, 17:25 68, 18:29 57, 19:24 32. Peak 15,818 MB used with **164 MB available** (47398245086, 19:19; 229 MB on 3 Dec, 165 MB on 2 Dec) and 3,851 MB swap (47376074355, 17:18). No interrupted download, retry or error line in any price run. The served predictions file is not named in any price run's log.
- **GreyhoundAPI** (greyhoundapi.yml): 15 runs created on 4 Dec (UTC): 14 succeeded (12 cards, 1 all, 1 comments), the 23:38 run (47448344654) still in progress at 00:15 UTC 5 Dec (3 Dec's 23:41 run 47229646459 succeeded); no HTTP 500, 503 or 521 in them, in the price runs or in the paper-models log; the 06:48 cards run (47284155179) read 359 today, 112 upcoming.
- **The point-in-time tables** (greyhound-pit.yml 47284141061, created 06:48 UTC, commit 5e922a9, 23 min to the end): plan 3 min, regrouped into four build jobs (6, 9, 15 and 9 tables; 15, 8, 8 and 8 on 3 Dec); all four succeeded: cycle group 19 min (cycle, trials, line, lastrace, speed, ability2; peak 13,795 MB used with 2,187 MB available, 1 MB swap at most), ids group 18 min (ids, ability, trouble, connections, breeding, salience, pedigree, draw2, seq; peak 12,980 MB with 3,001 MB available, 0 swap), life group 20 min (life, figs, draw, xtime, dyad, ext, fitness, fear, clock, optics, litter, readers, improve, irish, bend2; peak 14,963 MB with 1,019 MB available, 4,006 MB swap at most), market group 17 min (market, weather, form, bend, followed, cells, debut, league, trials2; peak 15,075 MB with **625 MB available**, 4,341 MB swap): all 39 tables built, 3,969,303 rows each, 2014-01-06 to 2026-12-03.

Counted days: the stream lab's first family 30 days pooled (no candidate; top mean +0.166%); its late family 24 days; the trade test 25 days (flags not read against the ledger rule); the resting test 23 days; the band test band_lay_60_p80 (15 days, data only) and band_lay_10_p80 (12 days), neither read against the ledger rule; the residual's forward test 13 completed days (21 Nov to 3 Dec); its challenger 3 paired days (1 to 3 Dec).

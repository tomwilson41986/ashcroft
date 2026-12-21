# racing² - Horse racing model review, 21 Dec 2026

The owner, 21 Dec 2026: "Do a full highly detailed review of our horse racing models. Can we improve the existing
model? Any new strategies we can try?"

The review of 17 Dec (`reports/model_review_1217.md`) had no data access: it ranked ideas from the record. This one ran
the untested ones. Five pieces of new work were done on real data, each registered in `reports/research_ledger.jsonl`
before its run. Ledger tags are in `code`. Nothing in the live model or trader was changed.

## 1. Answers

| Question | Answer |
|---|---|
| Is the live edge still there? | Yes. 82 days, GBP264,223 staked, CLV +3.65% (90% +2.65 to +4.67), GBP9,930 after commission. All 12 weeks positive, no decay resolved (`edge-trend-1221`) |
| Can the existing model be improved? | Yes, in the second stage, not mainly in the price model. The trader's forecast of the closing price misreads wide books. Reading the spread cut its error from 0.515 to 0.351 at the first read and, in the trader's replay, made GBP12.40 a day more (90% +0.56 to +24.38) on 11% less stake (`second-stage-1221`, `spread-close-replay-1221`) |
| Is it ready to go live? | No. The interval only just clears zero, the last 15 days alone do not resolve (+6.07, -13.78 to +26.08), the days were not blind, and an earlier version lost in November. It is frozen and registered for unseen days, 22 Dec to 28 Feb (`spread-close-forward-1222`) |
| Can the price model be improved? | A little. Two gains found earlier are not served: the seven feature fixes (-0.0009) and the HRB ratings block (-0.0015). They are registered to be tested together on 22 Dec (`iter135-fx-hrb-machine`) |
| New strategies? | Overnight betting and a jumps correction were tested today and fail. Section 6 lists what is left |

## 2. How the system makes money

| Stage | What it does | Finding |
|---|---|---|
| 1. Price model | Three LightGBM members, 1,263 features, forecasts the BSP without seeing today's market | Against the BSP it adds nothing about who wins: weight 0.025 (se 0.076) beside the BSP's 0.972. Against the 05:16 book it is worth almost as much as the market: 0.543 against 0.607 (1,392 races, `second-stage-1221`) |
| 2. Closing model | Blends our price with the market now to forecast the BSP | Two weights, fitted January-March 2026. The weakest part of the system: at 05:16 it is further from the BSP than our own price is |
| 3. The rule | Backs where expected CLV is 3% or more; lays at the BSP | Sound. The money is in the early price, not the pick (`phase5-execution-1119`: picks at the morning average -0.30%, at the price taken +8.29%, settled +3.64%) |

So we are not beating the closing market. We know early where the market will close. Improving stage 1 helps only as far
as stage 2 passes it on.

## 3. The live edge, measured to 20 Dec

Source: `edge-trend-1221`, the trader's own ledgers, CLV at the settled price after non-runner reductions.

| Segment | Stake GBP | CLV | 90% interval | P&L GBP |
|---|---|---|---|---|
| All | 264,223 | +3.65% | +2.65 to +4.67 | 9,930 |
| Great Britain | 219,737 | +3.42% | +2.38 to +4.43 | 7,850 |
| Ireland | 43,937 | +4.63% | +2.46 to +6.98 | 2,042 |
| All-weather | 68,827 | +4.29% | +2.49 to +6.06 | 3,251 |
| Jumps | 147,206 | +3.23% | +2.20 to +4.26 | 4,742 |
| Turf flat | 48,189 | +3.99% | +1.71 to +6.37 | 1,937 |
| To 21 Nov (earlier price blends) | 190,689 | +3.53% | +2.27 to +4.79 | 6,946 |
| From 22 Nov (the served blend) | 73,534 | +3.97% | +2.49 to +5.56 | 2,983 |
| First backs | 66,842 | +8.59% | | |
| Top-ups | 184,064 | +1.86% | | |

- Trend in CLV: +0.18 points a week (-0.15 to +0.48). Trend in value: -GBP1.50 a day each week (-11.12 to +8.04).
- To watch: the first backs' value a day falls GBP3.03 a week (-6.20 to +0.03), just short of resolved. The winter card
  is smaller, so this is not evidence of a weaker price.
- The GBP9,930 covers every ledger day; the record in TRADING.md counts full days only.

## 4. The finding: the closing model misreads wide books

**The fault.** When the lay price is more than 25% above the back price, the trader reads the market as the bare back
price (`model/race_book.py`, `market_now`). At 05:16 most long shots are quoted that way. Their back price is far below
where they will close, so they look much too short, and once the race is normalised every other runner is misread too.

Forecast against the BSP at the first read, 1,022 races, 19 Nov - 19 Dec, fitted only on earlier days:

| Forecast | Mean log error | KL divergence from the BSP book |
|---|---|---|
| The market alone, as the trader reads it | 0.617 | 0.1006 |
| Our price alone | 0.379 | 0.0708 |
| **Served closing model** | **0.515** | **0.0681** |
| Same two inputs, refitted | 0.400 | 0.0549 |
| **+ the mid price and the spread** | **0.351** | **0.0489** |
| + overnight price drift | 0.351 | 0.0488 |
| + share of money matched, last traded price | 0.347 | 0.0485 |

The served error is 1.081 on runners with a BSP over 32, against 0.552 with the spread. For 8-16 the served model is
slightly better (0.252 against 0.272), so the gain is not uniform. Overnight drift adds nothing.

**Does it make money?** The same days through the trader's own code, 35 days, 15 Nov - 19 Dec:

| | Served, 3% bar | Spread-aware, 3% bar | 1.5% bar | 0% bar |
|---|---|---|---|---|
| GBP a day | 93.65 | **106.05** | 90.83 | 81.73 |
| Difference a day (90%) | | **+12.40 (+0.56 to +24.38)** | -2.82 (-18.43 to +11.79) | -11.92 (-30.31 to +5.92) |
| Stake a day | 2,317 | 2,052 | 2,653 | 3,033 |
| CLV after cuts | +4.23% | **+5.39%** | +3.60% | +2.85% |
| Day's standard deviation | 114.22 | 108.05 | 113.25 | 116.04 |
| Down days | 7 | 4 | 7 | 9 |

**Where the gain comes from.** Mostly the same horses, bet better: on the 2,891 both arms back, CLV is +5.27% against
+4.05%. The 197 it adds earned +8.10%. It also drops 769 that earned +5.64%, which is a cost.

**Reasons for caution.**

- It met the reading registered before the run, but only just, and three bars were tried.
- The deflated Sharpe with every rule counted (852) is 0.002. The owner's 0.95 rule is not met.
- `closing-refit-replay-1109` tried a spread blend on 12 Oct - 8 Nov and lost GBP51.68 a day. That was an earlier price
  blend and a different form, but it is the same idea.
- Replays flatter: 156.20 a day against 104.44 on real fills in `topup-fix-1130`. At that ratio, +12.40 is about +GBP8.

**Next.** The weights are frozen and will be scored once, on days not yet raced: `spread-close-forward-1222`, 22 Dec to
28 Feb. With about 60 racing days an effect of about GBP9 a day or more can be resolved.

**A second reading from the same table.** In the served arm, 60% of the money (GBP48,600 of GBP81,108) goes on bets with
an expected CLV of 3-5%, and it earned -0.02%. Everything came from bets expected to earn over 5%. That agrees with the
real fills (`topup-real-fills-1207`: the 3-5% top-ups earned -0.01% from 9 Nov). Cutting that money has not raised
profit in earlier tests (`topup-fix-1130`, `variance-cuts-1217`), but it does cut turnover and daily swings.

## 5. The price model

| Area | State | What to do |
|---|---|---|
| Recipe (targets, trees, blend) | Searched over about 135 iterations; the three members correlate 0.992-0.995 | Stop searching here |
| Seven feature fixes | Passed 30 Nov, -0.0009 (`feature-fixes-1130`), not served | Retrain with them on |
| HRB ratings block | -0.0015 (`hrb-machine-1118`); failed only a CLV veto the owner has since removed | Retest inside the full blend: `iter135-fx-hrb-machine`, 22 Dec |
| All-weather correction | Served since 8 Dec | Registered reading 7 Jan |
| Jumps correction | **Tested today, fails** (`jumps-member-1221`): error -0.0038, but win probabilities resolved worse (Brier skill -0.00086, -0.00152 to -0.00019). It helped outsiders and novices, did nothing in handicaps and hurt chases | Closed |
| Chases | The one code where the morning price beats the model (`chase-error-1120`, +0.0074). Ratings, weights, pace and today's member have not fixed it | Open; no good idea left untested |
| Price level | Our price is 5-9% short of the BSP; one factor fixes the error but not the ranking (`price-level-1130`) | The spread-aware forecast makes it less important |
| Refit frequency | 28 days against 91 days: no difference (`retrain-cadence-1115`) | Leave |
| Serving | `track_draw_bias` is empty for every runner every day | Drop at the next retrain |

Development errors above are all read on the same window (Dec 2024 - Mar 2026), which has chosen the recipe many times.
Small gains there should be discounted.

## 6. Strategies

### Tested today

| Strategy | Result | Verdict |
|---|---|---|
| Start at 01:30 UK on the overnight books | -GBP1.26 a day (-9.01 to +6.39); -13.06 if night prices are 2% worse | Fails (`overnight-entry-1221`) |
| Start at 04:00 UK | -GBP4.47 a day (-9.63 to +0.32); -13.11 with the same allowance | Fails |

Night bets earn +8.00% after non-runner cuts, but they replace the 05:15 bets instead of adding to them, and later
non-runners take half of their value (+16.26% before cuts).

### Worth doing, in order

| # | What | Why | Status |
|---|---|---|---|
| 1 | Spread-aware closing model | Section 4 | Forward test registered, read 1 Mar |
| 2 | Retrain with the feature fixes, plus HRB ratings if they pass | Two gains already found | Test runs 22 Dec; the retrain is the owner's decision |
| 3 | No new money after 08:00; at most 2 top-ups | Both cut weak money | Registered readings 15 Jan and 7 Jan; do not change the rule before then |
| 4 | The lay book's overdue forward reading | The only candidate that could offset the back book. Its 30 days are complete; the run died on 17 Dec (`lay-book-corr-1217`) | Needs a run of its own |
| 5 | A 5% bar on the spread-aware forecast | For steadier days, not more profit | Only after 1 is read |

### Already closed: do not repeat

Resting orders (`horse-maker-1130`, every arm lost), late order-flow signals (`stream-late-signal-1117`), 100 rule
variants (`strat100-1124`, none beat the live rule), place, each-way and Tote (nightly `other-markets-*`, `tote-*`),
in-running exits, more frequent refits, betting on model agreement (`member-agreement-1120`).

## 7. Limits of this review

- The replays use books recorded on Betfair's delayed key; a price taken there is not a fill.
- The recorded books carry no traded volume (0 on 98.1% of first-read rows), so volume could not be tested properly. My
  first pounds check in `second-stage-1221` was void for this reason; the trader's replay replaced it.
- The locked holdout (from 28 Mar 2026) was not read.
- The code was not re-audited line by line; the audits of 11 and 24 Nov and the review of 17 Dec stand.

## 8. Sources

| Work | Run | Script |
|---|---|---|
| `edge-trend-1221`, `overnight-entry-1221`, `second-stage-1221`, `jumps-member-1221` | research-query 50894171167 | `research/queries/done/{edge_trend,overnight_entry,jumps_member}_1221.py` |
| `spread-close-replay-1221` | research-query 50900519464 | `research/queries/done/spread_close_replay_1221.py` |
| `spread-close-forward-1222` | to be read 1 Mar 2027 | `research/forward/spread_close_0301.py` |

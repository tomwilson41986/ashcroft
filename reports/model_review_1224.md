# Horse model review, 25 December 2026

racing² - UK and Irish horse model: approach, every feature, blocks, predictions, blending, execution

The question: "perform a detailed review of our approach to this problem. Review it, can we improve it? Review every single feature ... Any big feature blocks we are missing? Predictions - can we improve the distribution of our predictions. Curve, fit, long prices, short prices. Where do we have gaps ... Execution ... Blending with market a la Benter?"

## 1. The answer

**The approach is right. The price is the weak link, and it can be made much better.** The review found four things worth having. Numbers 1 and 4 chase the same money, so do not add the figures up:

| What | Price error | Money | Where it stands |
|---|---|---|---|
| **1. Retrain the price a new way** (section 2) | 0.3497 to 0.3222 on the studied year | About GBP43 a day on new winter days (27 to 61), one reviewer's judgement. The replay of the 54 recorded days gave +GBP115.87 (99.25 to 133.26), for the first version | Passed on past races. On the morning's card it held only where the race's name was right. The race-name fix it relies on is on. Needs your word |
| **2. Learn from our own past misses** | 0.3848 to 0.3720 on an unseen year | +GBP24.56 a day in the replay of the same 54 days (14.51 to 35.24) | Live from 26 December |
| **3. Read the race's name off the card** | 0.430 on the 79 jumps races it spoils (528 runners), against 0.383 on other races of the same kind and month | Real bets there closed at -0.72% (-5.44% to +3.82%, 230 horses); other jumps races +3.32% | On from Boxing Day's prices (your decision, 25 December) |
| **4. A market blend that reads every feature** | - | +GBP70.67 a day in the same replay (55.91 to 85.76), on the price from 26 December; about GBP40 on new winter days (15 to 65). On top of the retrained price it adds nothing we can measure | Not needed if you take number 1 |

- **Benter was right.** Number 2 is his idea: he read a horse's past misses to judge its best trip. Number 4 goes further than he did: his blend read two prices, his own and the market's.
- **No feature was found cheating.** All 1,335 were read. 230 have a fault, 544 add nothing of their own, and dropping them gains nothing.
- **The price curve is not the problem**, at short prices or long ones. What was missing is knowledge of the horse, and a better way to learn it.
- **Execution is sound.** Keep the 3% bar (bet only when we expect to beat the SP by 3%), the guard (never back at less than our own price), the lay at the SP and the GBP4,000 daily limit.

**How to read the figures.** Error is how far our price is from the Betfair SP, on average: at 0.35, a horse we make 10.0 typically goes off near 7 or 14. Lower is better (it is the mean absolute log of one price over the other). Brackets are 90% ranges. CLV, or closing value, is how much better than the SP the price we took was, per pound staked. **All money here is replayed, not won, unless it says real bets.** "54 recorded days", or "live record", is 29 Oct to 21 Dec 2026, run through the trader's own code at the prices we recorded. "Morning average prices" are a yardstick only: nobody was offered them. "Studied year" is 29 Mar 2025 to 27 Mar 2026, the days the work was tuned on, so its figures flatter. "Unseen year" is Dec 2023 to Dec 2024. "Deflated Sharpe" is how sure we can be that a gain is not just the best of many tries; your bar is 0.95. The locked holdout (28 Mar to 30 Sep 2026) was not scored, bar the four days in section 10.

## 2. The retrained price

You asked for more work through the night of 24 December. This is what came of it.

**Today's model learns runner by runner. The new one learns each race as a whole**, which is how the market prices it. It blends four models instead of three, reads nine new groups of features as well (section 7), and then adjusts each price for the horse's last five runs and what we got wrong on them.

| Studied year, 118,558 runners | Error | Gap to the SP across the whole race (lower is better) | Replay at morning average prices (a yardstick, not winnings) |
|---|---|---|---|
| The price from 26 December (0.3503 in section 4; here the misses are two days old, with a longer history) | 0.3497 | 63.98 | GBP309.50 a day (GBP250 to win, 325 days) |
| Retrained, first version (two models) | 0.3265 | 57.78 | GBP377.93 |
| **Retrained, second version (four)** | **0.3222** | **56.29** | **GBP386.94** |

**On the 54 recorded days the first version was read once**, through the trader's own code, against the price from 26 December:

| | Price from 26 December | Retrained |
|---|---|---|
| Replayed profit a day, backs closed at the SP | GBP124.71 | GBP240.58 |
| Value over the SP on the money staked | +6.01% | +12.25% |
| Staked a day | GBP2,154 | GBP2,015 |
| Losing days of 54 | 5 | 1 |
| Worst day | -GBP80 | -GBP24 |

**It is not worth GBP116 a day from now on.** A reviewer set to attack it puts January to March at about GBP43 a day over the price from 26 December (27 to 61) and a full year at GBP56 (39 to 76). The prices served in October to December were weaker than the one served now, and a replayed bet is not a fill.

**Your real bets back the new price.** Of the money you really staked from 1 to 28 October, which the model had no part in, the third it liked least was 6.46% worse than the SP and the third it liked most 12.15% better.

**Was it seeing something it should not?** It gained more on the recorded days than on the studied ones, so it was held back until this was settled:

- No sign it has seen a result: beside the SP, it says nothing more about who wins.
- With the day's results hidden, the features come out exactly the same, on all seven days checked.
- The same models fitted a year earlier gained as much on last autumn's races (0.0369) as on this autumn's (0.0376). Today's kind of model goes stale faster, and that accounts for the autumn as a whole. The last four weeks (26 November to 21 December) still gained more than a year earlier, 0.048 against 0.034.
- Priced from the morning's own card (one short model of its kind, five days, 1,566 runners) it kept about two-thirds of its gain: error 0.405 to 0.393, where the results table gave 0.387. The loss was in the 102 runners whose race had lost its name or trip (0.461 against 0.376). The other 1,464 did as well as on the table, give or take (0.389 against 0.388). **So the retrained price needs the race-name fix below.**

**What else was tried that night:**

| New piece | On the 54 recorded days, over the price from 26 December | Verdict |
|---|---|---|
| Last five runs only | +GBP11.93 a day (4.14 to 19.74) | Real but small; inside the retrained price |
| One weighted sum of all 1,416 columns | +GBP53.81 (42.54 to 65.11) | Real; not needed with the retrained price |
| Market blend that reads every feature | +GBP70.67 (55.91 to 85.76) | The same |
| Retrained price and that blend together | +GBP119.83 (99.28 to 141.27) | GBP3.96 more than the retrained price alone (-9.22 to +17.80): nothing |
| More weight on our price against the market | On April 2025 to March 2026: -GBP4.30 a day as staked (-12.96 to +4.47), +GBP17.12 at equal money (11.80 to 22.54) | Not a pass, both were needed: the trader's weights stay |

**So the simple form is the best one: change the price, leave the trader alone.**

### The race names the card loses

- **111 of 2,917 races from 1 October to 21 December were given the wrong race type because the page's date stood in place of the race's name** ("Sat 21st Nov 2026"). The card reader dropped any name with a grade in it ("Grade 2") or a going word ("Good", "Hard").
- 79 of them were jumps races priced as flat ones, 24 in December.
- Your real bets in those 79 races: 230 horses, GBP8,055 staked, closing value -0.72% (-5.44% to +3.82%). In the other jumps races: +3.32% (2.26% to 4.41%). The ranges overlap, so a loss is likely but not proven.
- **The fix gives the race its name and nothing else.** On five read days with 28 such races (216 runners) it took the new model's error there from 0.490 to 0.370 (0.121 lower, 0.086 to 0.158). No other race moved. The live price missed by 0.470 on those races.

## 3. Is the approach right?

Yes in outline. We forecast the Betfair SP without looking at today's market, blend that with the morning price, back early and lay at the SP.

- **The SP is the right target.** One race of SPs teaches as much as about 28 to 39 races of results. By the off our price adds nothing to what the SP says about who wins, so closing at the SP is right too.
- **Two things were wrong in the build.** The model learnt runner by runner instead of each race as a whole (section 2), and it never saw its own past misses, so it repeated them (section 4). The market blend's two simple weights looked like a third fault, but with the retrained price they do as well as anything bigger.

## 4. Predictions

### The curve, short prices and long prices

Leave the curve alone. Every way of bending it (stretching, smoothing, remapping) either failed a check or closed at most 0.2 of a 67.1 gap to the SP. Retraining closes 7.7 of the 64.0 left once the miss memory is on (section 2).

| Question | Finding |
|---|---|
| Short prices | Not biased the way a table by SP suggests. When we make a horse under 3.0, its chance at the SP is 1% to 2% smaller than we say |
| Long prices | The typical SP is longer than ours, yet at our prices of 24 to 200 these horses' chance at the SP is on average 4.2% bigger than we say (3.4% to 5.1%). Pushing them out would look better in a table and should give worse value; that was not replayed |
| What cannot be fixed by reshaping | About 94% of the error at 24 and over |
| Weighting our three models by price instead of by rank | Error -0.0012 (-0.0013 to -0.0010), no money in it. The retrained price already does this |

### Where the gaps are

1. **Our own misses.** Corrected in the live price from 26 December (below).
2. **Thin form.** Maidens, novices, bumpers and juveniles: error 0.452 against 0.323 elsewhere. Still open: Betfair's published forecast price cut the error here but cost money in the replay (section 7).
3. **Irish bumpers.** When we make one under 6.0, its chance at the SP is about 7% smaller than we say (5% to 9%).
4. Not gaps of their own: Ireland as a whole, class, tracks, big fields, chases.

### Learning from our own misses ("miss memory")

If a horse closed shorter than we said last time, it tends to again. So do horses whose recent rivals have since closed shorter than we said, and the rides of a jockey we keep misreading. The layer adds those three up, fades them with time, and moves today's price. It has three fitted numbers.

| Where it was read | Error before | After | Money in the replay |
|---|---|---|---|
| Unseen year, 121,207 runners | 0.3848 | 0.3720 | +GBP43.38 a day (37.58 to 49.58) at morning average prices |
| Studied year, 118,558 runners | 0.3617 | 0.3503 (0.3497 in section 2, a later working of the same price) | +GBP38.59 a day (32.49 to 44.83), the same way |
| 54 recorded days, 17,089 runners, priced as the 03:00 run does it | 0.3971 | 0.3904 | +GBP24.56 a day (14.51 to 35.24) through the trader's code |

- Better in every price band, and ahead on 41 of the 54 days. CLV 6.01% against 4.59%, on less money staked.
- The horse alone is not enough: +GBP3.32 a day on the live record (-5.59 to +12.02).

- The deflated Sharpe is 0.753, under your 0.95 bar. It goes live on your word, as a closer price, not as a proven profit.
- The same shifts dealt to the wrong horses lose GBP13.03 a day, so the replay does not pay for movement alone.

### What our price still leaves over ("residual member")

A second correction, since overtaken by the retrained price: it reads 118 of the model's own features and learns what the price, memory included, still gets wrong. It does not see the market.

| Where it was read | Error before | After | Money in the replay |
|---|---|---|---|
| Unseen year, 120,836 runners | 0.3721 | 0.3637 | +GBP25.93 a day (21.17 to 30.87) at morning average prices |
| Studied year, 117,628 runners | 0.3500 | 0.3435 | +GBP12.92 a day (8.73 to 17.09), the same way |
| Live record, 17,089 runners, 54 days | 0.3899 | 0.3833 | +GBP10.12 a day (2.72 to 17.61) on top of the memory |

- **Most of the error gain is a redrawn price curve, and that part earns nothing** (-GBP1.78 a day, -6.58 to +3.30). The rest is knowledge of the horse: it beats the curve by GBP11.90 a day (3.71 to 20.07).
- Given the wrong horses' features it loses GBP7.59 a day, so the replay is not paying for movement alone.
- The deflated Sharpe is 0.145. Do not serve it: the retrained price does the same job and made far more in the replay of the same days.
- **It gives the same answer on the morning card as on the results table**: eight days, 2,572 runners, error -0.0105 on the card and -0.0101 on the table, the two shifts correlating 0.981. It is written beside the live price each morning and changes no price and no bet. It is read once on 1 March; if the price is retrained before then, its days stop there.

## 5. Blending with the market, as Benter did

We already do it: the trader weighs the market's price now (0.774) with ours (0.263) to forecast the SP.

| What was tried in the blend | Result |
|---|---|
| Weights that change with the hour, price, race type or our uncertainty | Nothing |
| Reading the middle of the back and lay prices, and the gap between them, as well as the back price | Already found: nearer the SP at 05:16 (a gap of 48.9 against 68.1). On trial until 1 March |
| A learned blend: the market, our price and 23 plain facts about the horse | GBP38.04 a day more in the replay (below). Since beaten by the blend that reads every feature, and neither is needed with the retrained price (section 2) |
| Fitted to winners instead of the SP | Worse |

**Replayed on the recorded books of 1 October to 21 December, 82 days:**

- The learned second stage makes GBP38.04 a day more than today's two weights (26.13 to 50.38), ahead on 58 days. At equal stakes the lead is GBP13.26 (1.77 to 24.97); the rest is staking more.
- **The facts earn, the redrawn prices lose.** Its reading of the two prices alone loses GBP14.57 a day against today's rule (-22.50 to -6.50). The facts on top of that add GBP52.61 (41.56 to 63.68).
- So only the facts were kept, added to today's rule: GBP18.18 a day over the miss memory in the replay of the 54 days (4.42 to 32.17). Dealt to the wrong horses they lose GBP56.12 a day.
- Its deflated Sharpe is 0.136 and these days had been read before. It runs on paper and is read once on 1 March, but the blend that reads every feature already beat it by GBP52.50 a day on the same days (38.05 to 66.96).

## 6. Every feature

All 1,335 served features were read from the code by one reviewer, checked by a second, and measured on 633,535 real runners. **Every one has a row, with what it measures, how, its fault and its repair, in `outputs/model_review_1224/feature_verdicts_1224.xlsx`.**

| Verdict | Features | How much the main model leans on them |
|---|---|---|
| Keep | 260 | 39.8% |
| Fix: a real fault in the arithmetic or the data | 230 | 34.5% |
| Shrink: trusts a small sample too much | 86 | 4.5% |
| Combine: one of several readings of one thing | 128 | 4.4% |
| Watch | 87 | 5.8% |
| Drop: a copy, or nothing of its own | 544 | 11.0% |

**No feature was found that sees its own race's result.** Of the 1,260 that differ between horses in the same race, 1,168 point the same way in all six years.

### Can the features be made more robust?

- **Yes for jockeys, trainers and pedigrees.** With few runs to go on, they start from the wrong average. The clearest case is the jockey upgrade: for little-used riders it points slightly the wrong way. The six worst cases, with the repair for each, are in `outputs/model_review_1224/SYNTHESIS_features.md`.
- **No for the horse's own form.** Pulling it to the average makes it worse.
- **No single feature has much left to give.** The strongest link any one has with what our price gets wrong is 0.034, where 1 would be perfect. Added up they do: a sum of every feature, old and new, made GBP53.81 a day more in the replay (section 2).

### The faults that touch most of the model

There are 19; the workbook's Faults sheet has the exact repair for each. The largest:

| Fault | Features | Share of gain |
|---|---|---|
| Debutants and exposed horses priced on two scales in one race | 4 | 13.4% |
| A run not finished vanishes from the lengths and figure windows | 99 | 9.5% |
| Prize money used as raw pounds times position squared | 26 | 8.8% |
| Time figures: pooled trips, a clipped allowance, freak times | 30 | 3.5% |
| Jockey and trainer ratings not centred | 10 | 1.9% |
| "Non-Handicap" races counted as handicaps (5% of runners) | 13 | about 1.75% |
| Weight after the claim in training, before it live | 8 | 0.6% |

Share of gain is how much the model leans on those features, not what a repair would earn. **Tested together, all the repairs took 0.0013 off the error (0.0008 to 0.0018) and showed no extra money.** They are right to do so the numbers mean what they say, not for profit, and they are already in the retrained price.

### Can we combine features?

There are 1,335 columns but only 661 distinct groups. 102 are exact or near copies. Three ideas were tested:

- **One composite block** of 17 features: a steady level for each measure of ability, whether recent runs were better or worse than that (by trip, going, course, yard and time off), and one overall figure.
- **The 60 strongest inputs offered twice.** The idea was to give the model a second chance at each.
- **Dropping 544 columns marked as copies or as having nothing of their own.** Tidiness only.

**Results, main model, two refits each, 141,867 runners, 28 Dec 2024 to 27 Mar 2026:**

| Change | Error | Getting the race in the right order | Replay of the 3% rule at morning average prices (a yardstick, not winnings) |
|---|---|---|---|
| Today's features | 0.3679 | 0.7361 | +7.98%, GBP101,554 |
| **With the composite block** | **0.3559**, -0.0120 (-0.0126 to -0.0114) | +0.0021 (0.0010 to 0.0032) | **+8.62%, GBP116,440** |
| 544 columns dropped | +0.0002 (0.0000 to 0.0005) | -0.0009 (-0.0014 to -0.0002) | +7.93%, GBP100,856 |
| Strongest inputs offered twice | +0.0001 (-0.0002 to 0.0004) | -0.0010 (-0.0017 to -0.0004) | +7.96%, GBP101,338 |

- **The composite is the largest step any block has given.** One model with it beats today's three-model blend (0.3643); half and half the two give 0.3547. **Its money in the blend is smaller than the table suggests**: in the main model only, half and half with today's blend, it adds GBP7.45 a day (2.50 to 12.58) to GBP287.82, at average morning prices. The main model alone gains more only because it starts from less.
- The composite does not look ahead: with later days taken out of the database, none of its figures moved.
- Its size is flattered, because it was designed after today's misses on these same days had been studied. It goes live only as part of the retrained price (section 2).
- Dropping and repeating features do not help. Neither is adopted.
- **The test you asked for on 24 December (iteration 139, finished 25 December): it passes.** The composite, the seven blocks and the repairs went into all three of today's models together. On the same runners the blend's error falls from 0.3643 to 0.3483 (-0.0160, -0.0167 to -0.0153, in five of five periods). The composite gives -0.0104 of that and the rest -0.0056. With the miss memory on both sides it is 0.3518 to 0.3383, and the replayed 3% rule makes GBP53.08 a day more (45.28 to 60.83), at average morning prices. These are the days the features were designed on, so this size is flattered too.
- **The retrained price is still better than that**: 0.3260 against 0.3383, and GBP30.33 a day more (23.54 to 37.13). The new features give about half of its gain and the new way of learning the other half. So there is no case for putting the new features live on their own.


## 7. Feature blocks: what is missing

| Block | Finding |
|---|---|
| Our own misses on the horse, its rivals and the jockey | Live from 26 December. Section 4 |
| One composite of form, recency and fit to today's race | Error -0.0120 in the main model, the most of any block. In the retrained price. Section 6 |
| The company a horse has kept, its past rivals re-rated on what they have done since | Error -0.0035 beside the composite (-0.0040 to -0.0029). In the retrained price |
| Betfair's published forecast price | Error -0.0029 (-0.0044 to -0.0014) on the live record, all of it in maidens, novices, juveniles and bumpers, but fading: -0.0060, -0.0044, -0.0004 in October, November, December. **Closed: it costs money.** In the replay the trader made GBP21.88 a day less with it (-31.21 to -12.79). It pulls our price towards the market we bet against |
| Seven blocks built and registered on 13 November, never read | Error -0.0046 (-0.0050 to -0.0042) in the main model, -0.0019 in the blend with only that model changed. Five reviewers tried to break it: real, no look ahead, faults repaired. No money seen from it alone. In the retrained price. The signal is horses dropping in real class, which start shorter than we say |
| Point-to-point results | Not held. The main gap for thin-form jumps races. Size: no data found |
| Sale prices | -0.0040 (-0.0062 to -0.0018) in flat maidens and novices, but our file ends in July 2025. Needs a dated source before the 2027 season |
| Sectionals | A year is missing from training (Jun 2025 to Apr 2026); the database could fill part of it, flat and all-weather only |
| Pace, style and draw rebuilds; in-running lows; weather; ratings from finishing orders | Closed: tried, or worth 0.0005 at most |

## 8. Execution

The rule is sound and stays as it is (section 1).

| Idea | Result |
|---|---|
| Stake GBP800 to win six hours or more before the off, 400 at three, 200 after | +GBP8.54 a day (0.35 to 17.89), deflated Sharpe 0.748. It is more risk, not better picks. Forward test from 26 December, read on 1 March |
| Taking 6 or 10 prices down the book instead of 3 | Nothing. Closed |
| A fault that let the replay match more money than was on offer | Mended. It made no difference (GBP0.26 a day), so past tests stand |
| Replay against real fills | Over 82 days from 1 October the replay made GBP37.95 a day more than your real bets (18.81 to 59.31), nearly all of it in October. On the 54 days used in this report the gap is about GBP5. **For new days, plan on the reviewers' lower figures in section 1, not the replay's** |
| Working out expected CLV without the random simulation | No difference |

One lesson for every later test: **a change that borrows the market's view must be read on money before it is served**, whatever its error says.

## 9. What changes now

1. **From 26 December: the miss memory prices the live card** (your decision, 24 December), with the all-weather correction refitted to sit on it.
2. **Beside it, unseen by the trader:** the second version of the retrained price, made each morning from the day's first card. No bets. Its test (candidate-forward-1225) is registered and is read once, on or after 1 March.
3. **From 26 December: races keep their names** (your decision, 25 December). On Boxing Day's own card it gave 10 of 77 races their names back, the King George among them, and changed nothing else.
4. **Your decision: serving the retrained price.** My advice is from 16 January: the test of stopping new bets at 08:00 is read on the 15th, and there will be three weeks of mornings behind it. **That means going live before its own test is read on 1 March, so it is a judgement, not a proven gain.** Waiting for March costs about GBP43 a day if the reviewer is right. It would replace today's price, the miss memory and the all-weather correction; the trader's rule would not change.
5. **Before it could be served:** it must be ready in time. On its first run the whole price took 47 minutes, so a 03:25 start should have it done by about 04:25, before the trader starts at 05:15. That matters: two-thirds of the replayed gain comes from bets before 07:00 (GBP78 of the GBP116 a day).
6. **Nothing else in the live rule changes** before the January and March readings.

## 10. What was wrong, and is fixed

- The predictions on 23 December priced 22 December's card. The run now refuses a card that repeats an earlier day and reads Betfair's.
- The research loop scored four days past the holdout's start (1,208 runners). It now stops before 28 March.
- Two research runs on 24 December left files of 50 and 120 features a runner on the public repository. Both were deleted the same day and the scripts no longer write them there.

## 11. What was not checked

- The money on the 54 days is replayed, not won. Section 8 has the gap to your real bets.
- The second version of the retrained price, the one that would go live, has been read on the studied year only. The recorded days were read once, with the first.
- One warning on that second version: its change from the first seems to know a little about winners beyond the SP (weight 0.296, standard error 0.159). It may be chance, but it is the sign to watch for a model seeing something it should not.
- The checks on the morning's card did not fully pass. For the weighted sum, card and results table agreed at 0.937 where 0.95 was asked (0.983 where the card had the race's name and trip), and it kept 94% of its gain. For the retrained kind of price the check was undecided: five days, about two-thirds of the gain kept (section 2).
- January to March is the weaker season for this gain (first version, at morning average prices: +GBP42 a day in January to March 2026 against +GBP59 in October to December 2025), and only one such winter could be read.
- 1,029 rules had been counted by the last test. The first version of the retrained price has a deflated Sharpe above 0.99 on the recorded days; the second has not been read there. The miss memory (0.753) and the last-five-runs layer (0.22) do not reach 0.95.
- The morning run of the retrained price has been tried once, on 21 December's stored card. It took 47 minutes, and inside each race its prices agreed closely with the ones made for the test (correlation 0.990). It has not yet run on a real morning.

## 12. Sources

Ledger tags, each with its run: iter139-repairs-seven-composite, candidate-live-1225, candidate-live-attack-1225, candidate-stale-year-1225, cand-card-1225, sum-card-1225, card-race-facts-1225, card-race-names-1225, candidate-knows-results-1225, blend-systems-live-1225, stage2-all-live-1224, stage2-live-attack-1225, leftover-live-1224, leftover-live-attack-1225, seq-layer-live-1224, lab-cand-sum-1225, lab-cand-v2-1225, lab-cand-v2-layer-1225, lab-class-move-beside-composite-1224, serve-miss-memory-1224, miss-memory-1224, memory-layer-1224, memory-layer-live-1224, miss-memory-live-1224, memory-as-served-1224, residual-money-check-1224, residual-member-parity-1224, second-stage-money-check-1224, second-stage-facts-1224, rob-blocks-cut-1224, composite-cut-1224, iter138-feature-repairs-1224, layer-spread-replay-1224, residual-member-1224, residual-live-1224, second-stage-gbm-1224, second-stage-live-1224, benter-by-time-1224, blend-weights-1224, forecast-price-live-1224, forecast-price-replay-1224, execution-fill-and-sizing-1224, deep-ladder-1224, ev-draws-replay-1224, feature-audit-1224, iter136-unserved-blocks, iter137-drop-composite-repeats (`reports/research_ledger.jsonl`). Curve, price-band and gap figures: `outputs/model_review_1224/SYNTHESIS_predictions.md`. Feature figures: `outputs/model_review_1224/SYNTHESIS_features.md`, `feature_verdicts_1224.csv`, `feature_audit_1224.csv`.
